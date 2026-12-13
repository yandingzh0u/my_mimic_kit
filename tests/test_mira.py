"""Welded MIRA contracts: Signed Eq.9 Even-ICNN BCE discriminator, 68-D NRMSE WM, Muon, ReturnSampler, checkpoints."""

import copy
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import gymnasium.spaces as spaces
import pytest
import torch
import yaml

from anim.mjcf_char_model import MJCFCharModel
from anim.motion import LoopMode, Motion
from anim.motion_lib import MotionLib
from envs.add_env import ADDEnv, build_disc_error_groups, compute_disc_obs
from envs.carry_env import CarryEnv
from envs.deepmimic_env import DeepMimicEnv, compute_tracking_error
from learning.mira.world_model import prefetch_reference_horizon
from learning.agent_builder import build_agent
from learning.mira import (
    BallObjectAdapter,
    BoxCarryObjectAdapter,
    CircularTrajectoryBuffer,
    EvenICNNDiscriminator,
    HybridMuonAdam,
    LieGenCoordRepresentation,
    MuonOptimizer,
    NullSceneObjectAdapter,
    PhaseReturnSampler,
    ResidualReplayBuffer,
    compute_gaussian_tracking_reward,
    compute_gaussian_tracking_reward_from_metrics,
    compute_soft_termination,
    env_has_scene_geometry,
    quat_to_rotmat,
    rotmat_to_quat,
    safe_exp_map_to_quat,
    safe_quat_log_diff,
    signed_eq9,
)
from learning.mira_agent import MIRAAgent
from learning.mira_model import (
    ADDPairErrorMetrics,
    DEFAULT_ACTOR_HIDDEN,
    DEFAULT_CRITIC_HIDDEN,
    DEFAULT_DISC_HIDDEN,
    DEFAULT_DYNAMICS_HIDDEN,
    FEATURE_DIM,
    MIRAModel,
    MONOTONE_SCHEMA_VERSION,
    aggregate_error_metrics,
)
import util.torch_util as torch_util


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "data/agents/mira_humanoid_agent.yaml"


@pytest.fixture(autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class MockHumanoidEnv:
    _global_obs = True

    def __init__(self, obs_dim: int = 32, action_dim: int = 28):
        self._kin_char_model = MJCFCharModel("cpu")
        self._kin_char_model.load(str(ROOT / "data/assets/humanoid/humanoid.xml"))
        self._obs_dim = obs_dim
        self._action_dim = action_dim

    def get_obs_space(self):
        return spaces.Box(-float("inf"), float("inf"), shape=(self._obs_dim,))

    def get_action_space(self):
        return spaces.Box(-1.0, 1.0, shape=(self._action_dim,))

    def get_disc_obs_space(self):
        return spaces.Box(-float("inf"), float("inf"), shape=(172,))

    def get_disc_error_groups(self):
        return build_disc_error_groups(1, 15, 15, 28, 172)

    def get_num_disc_obs_steps(self):
        return 1

    def get_num_envs(self):
        return 4


def base_config():
    return yaml.safe_load(CONFIG.read_text())


def small_config():
    cfg = base_config()
    cfg["model"]["actor_hidden_dims"] = [64, 64, 32]
    cfg["model"]["critic_hidden_dims"] = [64, 32]
    cfg["model"]["dynamics_hidden_dims"] = [64, 64, 64]
    cfg["model"]["disc_hidden_dims"] = [32, 32]
    cfg["traj_buffer_size"] = 32
    cfg["wm_horizon"] = 4
    cfg["wm_batch_size"] = 16
    cfg["disc_batch_size"] = 32
    cfg["disc_buffer_size"] = 512
    cfg["disc_warmup_steps"] = 10
    cfg["disc_updates_per_iter"] = 4
    return cfg


def physical_pair(env, count=64):
    def sample():
        root = torch.randn(count, 3)
        rotation = torch_util.exp_map_to_quat(torch.randn(count, 3))
        joints = env._kin_char_model.dof_to_rot(torch.randn(count, 28))
        body_pos, body_rot = env._kin_char_model.forward_kinematics(root, rotation, joints)
        root_vel, root_ang_vel, dof_vel = (
            torch.randn(count, 3),
            torch.randn(count, 3),
            torch.randn(count, 28),
        )
        obs = compute_disc_obs(
            root[:, None], rotation[:, None], root_vel[:, None],
            root_ang_vel[:, None], joints[:, None], dof_vel[:, None], body_pos[:, None], True,
        )
        state = (root, rotation, body_rot, body_pos, root_vel, root_ang_vel, dof_vel, joints)
        return obs, state

    return sample(), sample()


# ---------------------------------------------------------------------------
# Physical Error Geometry & 124-D Even-ICNN W1-GP Invariants
# ---------------------------------------------------------------------------

def test_metrics_match_real_fk_evaluator_including_body_world_rotation():
    env = MockHumanoidEnv()
    (policy, p), (reference, r) = physical_pair(env)
    features = ADDPairErrorMetrics(env)(policy, reference)
    actual = aggregate_error_metrics(features)
    expected = compute_tracking_error(
        root_pos=p[0], root_rot=p[1], body_rot=p[2], body_pos=p[3],
        tar_root_pos=r[0], tar_root_rot=r[1], tar_body_rot=r[2], tar_body_pos=r[3],
        root_vel=p[4], root_ang_vel=p[5], dof_vel=p[6],
        tar_root_vel=r[4], tar_root_ang_vel=r[5], tar_dof_vel=r[6],
    )
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    assert features.shape == (64, FEATURE_DIM)
    assert FEATURE_DIM == 64
    assert (features >= 0).all()
    zero = ADDPairErrorMetrics(env)(policy, policy)
    torch.testing.assert_close(zero, torch.zeros_like(zero), rtol=0, atol=1e-6)
    assert ADDPairErrorMetrics(env)(policy[:0], reference[:0]).shape == (0, FEATURE_DIM)
    # SuperMimic Gaussian tracking reward from 64-D geodesic metrics matches exact quaternion formula
    r_from_metrics = compute_gaussian_tracking_reward_from_metrics(features, dt=1.0 / 30.0)
    rep = LieGenCoordRepresentation(env=env)
    p_state = torch.cat((p[0], p[1], p[4], p[5], p[7].flatten(-2), p[6]), dim=-1)
    r_exact = compute_gaussian_tracking_reward(
        rep=rep, state=p_state, body_pos=p[3], body_rot=p[2],
        ref_root_pos=r[0], ref_root_rot=r[1], ref_root_vel=r[4], ref_root_avel=r[5],
        ref_dof_vel=r[6], ref_body_pos=r[3], ref_body_rot=r[2],
        dt=1.0 / 30.0,
    )
    torch.testing.assert_close(r_from_metrics, r_exact, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("offset", [0.0, -1e-6, 1e-6, -0.001, 0.001])
def test_pi_boundary_rotations_match_actual_fk(offset):
    env = MockHumanoidEnv()
    char = env._kin_char_model
    cases = [(0, axis) for axis in range(3)]
    cases += [
        (body, component)
        for body in range(1, 15)
        for component in range(char.get_joint_dof_dim(body))
    ]
    count = len(cases)
    root_pos = torch.zeros(count, 3)
    root_exp_map = torch.zeros(count, 3)
    dof = torch.zeros(count, 28)
    for index, (body, component) in enumerate(cases):
        if body == 0:
            root_exp_map[index, component] = torch.pi + offset
        else:
            dof[index, char.get_joint_dof_idx(body) + component] = torch.pi + offset
    root_rot = torch_util.exp_map_to_quat(root_exp_map)
    joint_rot = char.dof_to_rot(dof)
    body_pos, body_rot = char.forward_kinematics(root_pos, root_rot, joint_rot)
    identity_root = torch.zeros_like(root_rot)
    identity_root[:, -1] = 1
    identity_joints = char.dof_to_rot(torch.zeros(count, 28))
    ref_pos, ref_rot = char.forward_kinematics(root_pos, identity_root, identity_joints)
    zeros3 = torch.zeros(count, 3)
    zeros28 = torch.zeros(count, 28)
    policy = compute_disc_obs(
        root_pos[:, None], root_rot[:, None], zeros3[:, None],
        zeros3[:, None], joint_rot[:, None], zeros28[:, None], body_pos[:, None], True,
    )
    reference = compute_disc_obs(
        root_pos[:, None], identity_root[:, None], zeros3[:, None],
        zeros3[:, None], identity_joints[:, None], zeros28[:, None], ref_pos[:, None], True,
    )
    features = ADDPairErrorMetrics(env)(policy, reference)
    expected = compute_tracking_error(
        root_pos, root_rot, body_rot, body_pos,
        root_pos, identity_root, ref_rot, ref_pos,
        zeros3, zeros3, zeros28, zeros3, zeros3, zeros28,
    )
    assert torch.isfinite(features).all()
    torch.testing.assert_close(aggregate_error_metrics(features), expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("incompatible", ["global", "frames", "groups", "character"])
def test_unsupported_physical_layouts_fail_explicitly(incompatible):
    env = MockHumanoidEnv()
    if incompatible == "global":
        env._global_obs = False
    elif incompatible == "frames":
        env.get_num_disc_obs_steps = lambda: 2
    elif incompatible == "groups":
        env.get_disc_error_groups = lambda: ()
    else:
        env._kin_char_model.get_dof_size = lambda: 27
    with pytest.raises(ValueError, match="requires"):
        ADDPairErrorMetrics(env)


def test_differentiable_lie_log_precision_and_rotmat_roundtrip():
    q0 = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    ax = torch.nn.functional.normalize(torch.tensor([[1.0, -2.0, 3.0]]), dim=-1)
    for theta in (1e-4, 1e-3, 0.5, 1.2):
        qp = torch.cat((ax * math.sin(0.5 * theta), torch.tensor([[math.cos(0.5 * theta)]])), dim=-1)
        qm = torch.cat((-ax * math.sin(0.5 * theta), torch.tensor([[math.cos(0.5 * theta)]])), dim=-1)
        # Differentiable safe_quat_log_diff matches exact 2*theta*ax & is antipodal/antisymmetric
        w_diff = safe_quat_log_diff(qp, qm)
        assert (w_diff - 2.0 * theta * ax).norm().item() / (2.0 * theta) < 1e-3
        torch.testing.assert_close(safe_quat_log_diff(-qp, qm), w_diff, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(safe_quat_log_diff(qm, qp), -w_diff, rtol=1e-5, atol=1e-6)

    # Smooth finite gradient at exact identity qa == qb
    qa = q0.clone().requires_grad_(True)
    log0 = safe_quat_log_diff(qa, q0)
    torch.testing.assert_close(log0, torch.zeros_like(log0), rtol=0, atol=1e-7)
    log0.sum().backward()
    assert torch.isfinite(qa.grad).all()

    # rotmat_to_quat exact roundtrip with quat_to_rotmat
    q_rand = torch_util.exp_map_to_quat(torch.randn(16, 3))
    R = quat_to_rotmat(q_rand)
    torch.testing.assert_close(quat_to_rotmat(rotmat_to_quat(R)), R, rtol=1e-5, atol=1e-5)


def test_welded_architecture_defaults_and_even_icnn_invariants():
    torch.manual_seed(7)
    env = MockHumanoidEnv()
    cfg = base_config()
    assert tuple(cfg["model"]["actor_hidden_dims"]) == DEFAULT_ACTOR_HIDDEN == (2048, 1024, 512, 256)
    assert tuple(cfg["model"]["critic_hidden_dims"]) == DEFAULT_CRITIC_HIDDEN == (512, 512, 256)
    assert tuple(cfg["model"]["dynamics_hidden_dims"]) == DEFAULT_DYNAMICS_HIDDEN == (2048, 2048, 2048)
    assert cfg["model"].get("disc_hidden_dims") is DEFAULT_DISC_HIDDEN is None
    assert "disc_gp_weight" not in cfg
    assert float(cfg["disc_lr"]) == pytest.approx(1e-3)
    assert cfg["action_bound_weight"] == pytest.approx(1.0)
    assert cfg["action_rate_weight"] == pytest.approx(0.01)

    model = MIRAModel(cfg["model"], env)
    actor_linears = [m for m in model._actor_layers if isinstance(m, torch.nn.Linear)]
    actor_lns = [m for m in model._actor_layers if isinstance(m, torch.nn.LayerNorm)]
    assert [m.out_features for m in actor_linears] == list(DEFAULT_ACTOR_HIDDEN)
    assert len(actor_lns) == len(DEFAULT_ACTOR_HIDDEN)
    assert model._critic_out.out_features == 1

    disc = model._disc
    assert isinstance(disc, EvenICNNDiscriminator)
    assert MONOTONE_SCHEMA_VERSION == 20
    assert disc.in_dim == 124
    assert disc.hidden_dims == (124, 124)
    assert not hasattr(disc, "group_slices")
    assert not hasattr(disc, "group_ids")

    # Verify exact König-Base Buckingham Pi scale structure (only L0, T0, sqrt(15))
    L0 = disc.length_scale.item()
    T0 = disc.time_scale.item()
    sqrt_B = math.sqrt(15.0)
    assert 0.2 < L0 < 1.0 and T0 > 0.0
    sc = disc.residual_scale
    torch.testing.assert_close(sc[0:3], torch.full((3,), L0 / sqrt_B))
    torch.testing.assert_close(sc[3:45], torch.full((42,), L0))
    torch.testing.assert_close(sc[45:48], torch.full((3,), 1.0 / sqrt_B))
    torch.testing.assert_close(sc[48:90], torch.ones(42))
    torch.testing.assert_close(sc[90:93], torch.full((3,), (L0 / T0) / sqrt_B))
    torch.testing.assert_close(sc[93:96], torch.full((3,), (1.0 / T0) / sqrt_B))
    torch.testing.assert_close(sc[96:124], torch.full((28,), 1.0 / T0))

    # 1. Bit-exact e(0) == 0 and grad e(0) == 0
    x0 = torch.zeros(1, disc.in_dim, requires_grad=True)
    e0 = disc.forward_energy_normalized(x0)
    assert e0.item() == 0.0
    g0 = torch.autograd.grad(e0.sum(), x0)[0]
    assert torch.isfinite(g0).all() and torch.allclose(g0, torch.zeros_like(g0), atol=1e-6)

    # 2. Bit-exact even symmetry e(-x) == e(x) and f(-x) == f(x)
    x = torch.randn(64, disc.in_dim) * sc.unsqueeze(0) * 0.2
    torch.testing.assert_close(disc.forward_energy(x), disc.forward_energy(-x), rtol=1e-6, atol=1e-6)

    # 3. Exact global convexity: e(t*x + (1-t)*y) <= t*e(x) + (1-t)*e(y)
    y = torch.randn(64, disc.in_dim) * sc.unsqueeze(0) * 0.2
    t = torch.rand(64, 1)
    lhs = disc.forward_energy(t * x + (1.0 - t) * y)
    rhs = t * disc.forward_energy(x) + (1.0 - t) * disc.forward_energy(y)
    assert (lhs <= rhs + 1e-5).all()

    # 4. Strict global 1-Lipschitz bound (||grad_xi f(xi)||_2 < 1.0), ray monotonicity & zero anti-monotonicity
    xi = x / sc.unsqueeze(0)
    xi_g = xi.detach().clone().requires_grad_(True)
    e_xi = disc.forward_energy_normalized(xi_g).squeeze(-1)
    assert torch.isfinite(e_xi).all() and (e_xi > 0.0).all()
    g_xi = torch.autograd.grad(e_xi.sum(), xi_g)[0]
    gn = g_xi.norm(dim=-1)
    assert (gn < 1.0 + 1e-6).all() and 0.4 < gn.mean().item() < 0.85
    ray_deriv = (xi_g * g_xi).sum(dim=-1)
    assert (ray_deriv >= e_xi - 1e-5).all() and (ray_deriv > 0.0).all()
    assert (disc.forward_energy(1.2 * x) > disc.forward_energy(x)).all()
    # Zero anti-monotonicity when zeroing physical groups (RR, DV, RP)
    for sl in (slice(0, 3), slice(45, 48), slice(96, 124)):
        xi_zero = xi.clone()
        xi_zero[:, sl] = 0.0
        assert (disc.forward_energy_normalized(xi_zero).squeeze(-1) <= e_xi.detach() + 1e-5).all()

    # 5. Exact Eq. 2-4 bit-scale reward r_t = -dt * log2(1 - sigmoid(-f)) = dt * softplus(-f) / ln(2)
    dt = 1.0 / 30.0
    r_zero = disc.forward_reward(torch.zeros(1, disc.in_dim), dt=dt)
    r_x = disc.forward_reward(x, dt=dt)
    r_smaller = disc.forward_reward(0.9 * x, dt=dt)
    assert (r_x > 0.0).all() and (r_smaller > r_x).all()
    assert abs(r_zero.item() - disc.max_step_reward(dt)) < 1e-6
    f_probe = torch.tensor([-2.0, 0.0, 0.5, 2.0, 5.0], requires_grad=True)
    r_probe = disc.energy_to_reward(f_probe, dt=dt)
    d_probe = torch.sigmoid(-f_probe.detach())
    torch.testing.assert_close(r_probe.detach(), -dt * torch.log2(1.0 - d_probe), rtol=1e-5, atol=1e-5)
    dr_df = -torch.autograd.grad(r_probe.sum(), f_probe)[0]
    torch.testing.assert_close(dr_df, disc.energy_grad_scale(f_probe.detach(), dt=dt), rtol=1e-6, atol=1e-6)
    x_huge = torch.full((1, disc.in_dim), 50.0) * sc
    assert torch.isfinite(disc.forward_energy(x_huge)).all()
    assert torch.isfinite(disc.forward_reward(x_huge, dt=dt)).all()

    # 7. Exact global SE(3), antipodal double-cover invariance & ADD obs parity of 124-D residual
    rep = model.dynamics.representation
    (policy, p), (reference, r) = physical_pair(env, count=12)
    s_a = rep.pack_state(p[0], p[1], p[4], p[5], p[7], p[6])
    s_b = rep.pack_state(r[0], r[1], r[4], r[5], r[7], r[6])

    res_orig = rep.canonical_signed_residual(s_a, s_b)
    assert res_orig.shape == (12, 124) and torch.isfinite(res_orig).all()
    torch.testing.assert_close(
        rep.canonical_signed_residual(s_a, s_a), torch.zeros_like(res_orig), rtol=0, atol=1e-6
    )

    # Double-cover sign flip q -> -q leaves 124-D signed residual identical
    s_a_neg = s_a.clone()
    s_a_neg[:, 3:7] = -s_a_neg[:, 3:7]
    s_a_neg[:, 13 : 13 + 14 * 4] = -s_a_neg[:, 13 : 13 + 14 * 4]
    torch.testing.assert_close(rep.canonical_signed_residual(s_a_neg, s_b), res_orig, rtol=1e-5, atol=1e-5)

    # Arbitrary global rigid transformation (q_g, t_g) in SE(3) preserves all 124 channels
    q_g = torch_util.exp_map_to_quat(torch.tensor([[0.7, -1.1, 0.4]]).expand(12, 3))
    t_g = torch.tensor([[3.5, -2.1, 1.4]]).expand(12, 3)

    def _transform_se3(st):
        rp, rr, rv, rw, jr, dv = rep.unpack(st)
        return rep.pack_state(
            torch_util.quat_rotate(q_g, rp) + t_g,
            torch_util.quat_mul(q_g, rr),
            torch_util.quat_rotate(q_g, rv),
            torch_util.quat_rotate(q_g, rw),
            jr, dv,
        )

    torch.testing.assert_close(
        rep.canonical_signed_residual(_transform_se3(s_a), _transform_se3(s_b)),
        res_orig,
        rtol=1e-4, atol=1e-4,
    )

    # disc_obs_pair_to_canonical_residual matches direct packed-state canonical_signed_residual
    res_from_disc = rep.disc_obs_pair_to_canonical_residual(policy, reference)
    torch.testing.assert_close(res_from_disc, res_orig, rtol=1e-3, atol=5e-4)

    # Smooth finite gradient flow back into state_a (even at s_a == s_b; fp32 FK roundoff ~1e-7 * cone curvature ~1e3 -> <1e-3)
    s_a_grad = s_a.detach().clone().requires_grad_(True)
    disc.forward_energy(rep.canonical_signed_residual(s_a_grad, s_a)).sum().backward()
    assert torch.isfinite(s_a_grad.grad).all()
    assert torch.allclose(s_a_grad.grad, torch.zeros_like(s_a_grad.grad), atol=1e-3)


def test_signed_eq9_spectral_bound_and_bce_midpoint_init():
    torch.manual_seed(13)
    # 1. Gershgorin spectral bound ||signed_eq9(M)||_2 <= 1.0 across diverse matrix shapes & signs
    for shape in ((124, 124), (64, 124), (124, 64), (16, 16)):
        for mat in (
            torch.randn(*shape) * 5.0,
            torch.rand(*shape) * 3.0,
            torch.randn(*shape) * (torch.rand(*shape) > 0.8).float(),
            torch.eye(shape[0], shape[1]) * 7.0,
        ):
            m_tilde = signed_eq9(mat)
            spec = torch.linalg.matrix_norm(m_tilde, ord=2).item()
            assert spec <= 1.0 + 1e-5, f"Spectral norm {spec} > 1 for shape {shape}"

    # 2. Global 1-Lip bound holds even after random arbitrary parameter perturbations (zero GP, zero SVD)
    disc = EvenICNNDiscriminator(in_dim=32, hidden_dims=(32, 32))
    with torch.no_grad():
        for p in disc.parameters():
            p.copy_(torch.randn_like(p) * 3.0)
    xi = (torch.randn(128, 32) * 5.0).requires_grad_(True)
    e = disc.forward_energy_normalized(xi).squeeze(-1)
    g = torch.autograd.grad(e.sum(), xi)[0]
    assert (g.norm(dim=-1) < 1.0 + 1e-5).all()
    # Evenness, zero anchor, convexity still hold after arbitrary parameter perturbations
    assert disc.forward_energy_normalized(torch.zeros(1, 32)).item() == 0.0
    torch.testing.assert_close(
        disc.forward_energy_normalized(xi.detach()),
        disc.forward_energy_normalized(-xi.detach()),
        rtol=1e-5, atol=1e-5,
    )
    yi = torch.randn(128, 32) * 5.0
    lam = torch.rand(128, 1)
    assert (
        disc.forward_energy_normalized(lam * xi.detach() + (1.0 - lam) * yi)
        <= lam * disc.forward_energy_normalized(xi.detach()) + (1.0 - lam) * disc.forward_energy_normalized(yi) + 1e-4
    ).all()

    # 3. One-shot midpoint out_bias initialization at step 0 prevents iter-0 sigmoid saturation
    disc2 = EvenICNNDiscriminator(in_dim=32, hidden_dims=(32, 32))
    assert not bool(disc2.bias_initialized.item())
    real_x = torch.randn(64, 32) * 0.1
    fake_x = torch.randn(64, 32) * 1.5
    loss1, stats1 = disc2.compute_bce_loss(real_x, fake_x)
    assert bool(disc2.bias_initialized.item())
    assert torch.isfinite(loss1)
    assert 0.6 < stats1["disc_d0"].item() < 0.999
    saved_bias = disc2.out_bias.item()
    # Second call must NOT re-overwrite out_bias
    disc2.out_bias.data.fill_(-0.25)
    _, _ = disc2.compute_bce_loss(real_x, fake_x)
    assert disc2.out_bias.item() == pytest.approx(-0.25)
    assert saved_bias < -0.5


def test_even_icnn_bce_update_and_quadrature_nrmse_loss():
    torch.manual_seed(47)
    env = MockHumanoidEnv()
    agent = MIRAAgent(small_config(), env, "cpu")
    (policy, p), (reference, r) = physical_pair(env, count=64)

    # Populate trajectory buffer with valid 4-step sequences
    s_all = torch.cat((p[0], p[1], p[4], p[5], p[7].flatten(-2), p[6]), dim=-1)
    a_all = torch.randn(64, 28) * 0.2
    for step in range(16):
        s_step = s_all[step * 4 : (step + 1) * 4]
        a_step = a_all[step * 4 : (step + 1) * 4]
        agent._traj_buffer.add(
            state=s_step,
            action=a_step,
            prev_action=a_step,
            done=torch.zeros(4, dtype=torch.bool),
            motion_id=torch.zeros(4, dtype=torch.long),
            motion_time=torch.full((4,), step * (1.0 / 30.0)),
            motion_offset=torch.zeros(4),
            episode_step=torch.full((4,), step),
        )

    # Populate exp_buffer with paired disc_obs / disc_obs_demo
    agent._exp_buffer.reset()
    for step in range(16):
        sl = slice(step * 4, (step + 1) * 4)
        agent._exp_buffer.record("disc_obs", policy[sl])
        agent._exp_buffer.record("disc_obs_demo", reference[sl])
        agent._exp_buffer.record("disc_valid", torch.ones(4))
        agent._exp_buffer.inc()

    # 1. _update_wm populates 1-step Real = p_WM^{(1)} buffer free; _update_disc trains Conical Even-ICNN via W1-GP
    assert agent._disc_real_buf.size == 0
    wm_info = agent._update_wm(4, record_disc_real=True)
    assert "wm_loss" in wm_info and agent._disc_real_buf.size >= 64
    assert not bool(agent._model._disc.initialized.item())

    disc_info = agent._update_disc()
    assert bool(agent._model._disc.initialized.item())
    assert bool(agent._model._disc.bias_initialized.item())
    for key in ("disc_loss", "disc_w1", "disc_er", "disc_ef", "disc_gn", "disc_d0"):
        assert key in disc_info and torch.isfinite(disc_info[key]).all()
    assert all(not param.requires_grad for param in agent._model.get_disc_params())
    assert not agent._model._disc.training

    # 2. Direct zero-GP BCE convergence check on separated Real vs Fake distributions
    disc_tmp = EvenICNNDiscriminator(in_dim=124, hidden_dims=(124, 124))
    opt_tmp = torch.optim.Adam(disc_tmp.parameters(), lr=1e-3)
    real_x = torch.randn(256, 124) * 0.02
    fake_x = torch.randn(256, 124) * 0.12
    for _ in range(30):
        loss_tmp, m_tmp = disc_tmp.compute_bce_loss(real_x, fake_x)
        opt_tmp.zero_grad()
        loss_tmp.backward()
        opt_tmp.step()
    assert m_tmp["disc_ef"].item() > m_tmp["disc_er"].item()
    assert m_tmp["disc_w1"].item() > 0.1
    assert 0.5 < m_tmp["disc_gn"].item() < 1.0

    # 3. Verify Quadrature-Defect Lie Integrator & Multi-Step Inertial-Normalized NRMSE WM loss
    assert agent._rep.quadrature_defect is True
    assert agent._rep.prediction_dim == 2 * (6 + env._kin_char_model.get_dof_size())
    s0 = s_all[:8]
    gt_s = torch.cat((r[0][:8], r[1][:8], r[4][:8], r[5][:8], r[7][:8].flatten(-2), r[6][:8]), dim=-1)
    dv_only = torch.zeros(8, agent._rep.prediction_dim)
    dv_only[:, :34] = torch.randn(8, 34) * 0.2
    dv_plus_q = dv_only.clone()
    dv_plus_q[:, 34:] = torch.randn(8, 34) * 0.5
    s_no_q = agent._rep.apply_prediction(s0, dv_only)
    s_with_q = agent._rep.apply_prediction(s0, dv_plus_q)
    torch.testing.assert_close(
        agent._rep.unpack(s_no_q)[5], agent._rep.unpack(s_with_q)[5], rtol=1e-6, atol=1e-6
    )
    assert (agent._rep.unpack(s_no_q)[4] - agent._rep.unpack(s_with_q)[4]).abs().max().item() > 1e-3

    inert_seq = agent._compute_inertial_rollout(s0, horizon_steps=1)
    inert_loss, _ = agent._compute_wm_loss(inert_seq, gt_s.unsqueeze(1), s0=s0)
    assert 0.99 < inert_loss.item() <= 1.0 + 1e-4

    pred_seq = s_with_q.unsqueeze(1).detach().clone().requires_grad_(True)
    wm_loss, wm_metrics = agent._compute_wm_loss(pred_seq, gt_s.unsqueeze(1), s0=s0)
    assert torch.isfinite(wm_loss) and wm_loss.item() > 0.0
    assert "wm_bryson_ref" in wm_metrics and "wm_rmse_dof_vel" in wm_metrics and "wm_rmse_joint_ori" in wm_metrics
    wm_loss.backward()
    assert pred_seq.grad is not None and torch.isfinite(pred_seq.grad).all() and pred_seq.grad.norm().item() > 0.0

    # 4. SuperMimic (reward_mode == "gaussian") remains 34-D Bryson untouched
    g_cfg = small_config()
    g_cfg["reward_mode"] = "gaussian"
    g_agent = MIRAAgent(g_cfg, env, "cpu")
    assert g_agent._rep.quadrature_defect is False
    assert g_agent._rep.prediction_dim == 34
    assert g_agent._update_disc() == {}
    assert set(g_agent._get_optimizers().keys()) == {"actor", "critic", "wm"}

    rew = agent.calc_disc_reward_from_obs(policy[:32], reference[:32])
    assert rew.shape == (32,) and torch.isfinite(rew).all() and (rew >= 0).all()
    rew_near = agent.calc_disc_reward_from_obs(policy[:32], policy[:32] + 1e-3 * torch.randn_like(policy[:32]))
    assert rew_near.shape == (32,) and torch.isfinite(rew_near).all() and (rew_near > 0).all()
    assert agent.calc_disc_reward_from_obs(policy[:0], reference[:0]).shape == (0,)

    # 5. Stationary scene object uses same-unit root_* InertialRMS floor (no explosion)
    agent_obj_floor = agent._bryson_weights.copy()
    orig_blocks_fn = agent._rep.bryson_loss_blocks

    def fake_blocks_with_static_obj(st):
        b = orig_blocks_fn(st)
        b["obj_pos"] = torch.zeros_like(b["root_pos"])
        return b

    def fake_pred_blocks_with_noisy_obj(st):
        b = orig_blocks_fn(st)
        b["obj_pos"] = torch.full_like(b["root_pos"], 0.01)
        return b

    try:
        agent._bryson_weights["obj_pos"] = 100.0
        call_idx = {"n": 0}

        def dispatch_blocks(st):
            call_idx["n"] += 1
            return fake_pred_blocks_with_noisy_obj(st) if call_idx["n"] == 1 else fake_blocks_with_static_obj(st)

        agent._rep.bryson_loss_blocks = dispatch_blocks
        l_static, _ = agent._compute_wm_loss(inert_seq, gt_s.unsqueeze(1), s0=s0)
        assert torch.isfinite(l_static) and l_static.item() < 1.15
    finally:
        agent._rep.bryson_loss_blocks = orig_blocks_fn
        agent._bryson_weights = agent_obj_floor

    # 6. Cosine LR schedule scales actor/critic/wm/disc optimizers cleanly
    assert set(agent._get_optimizers().keys()) == {"actor", "critic", "wm", "disc"}
    agent._lr_decay_iters = 100
    agent._lr_min_ratio = 0.15
    agent._iter = 0
    assert abs(agent._update_lr_schedule() - 1.0) < 1e-6
    assert abs(agent._disc_optimizer.param_groups[0]["lr"] - agent._disc_lr) < 1e-9
    agent._iter = 100
    assert abs(agent._update_lr_schedule() - 0.15) < 1e-6
    assert abs(agent._disc_optimizer.param_groups[0]["lr"] - agent._disc_lr * 0.15) < 1e-9


# ---------------------------------------------------------------------------
# Welded SuperMimic Components: Muon, ReturnSampler, Lie Kinematics, Buffer
# ---------------------------------------------------------------------------

def test_hybrid_muon_adam_splits_hidden_2d_weights_and_steps():
    env = MockHumanoidEnv()
    agent = MIRAAgent(small_config(), env, "cpu")
    opt_types = [type(o) for o in agent._actor_optimizer.optimizers]
    assert torch.optim.Adam in opt_types and MuonOptimizer in opt_types

    obs = torch.randn(8, env._obs_dim)
    loss = agent._model.eval_actor(obs).mode.square().mean()
    agent._actor_optimizer.zero_grad()
    loss.backward()
    before = agent._model._actor_layers[3].weight.detach().clone()
    agent._actor_optimizer.step()
    after = agent._model._actor_layers[3].weight.detach()
    assert torch.isfinite(after).all() and not torch.equal(before, after)


def test_phase_return_sampler_focuses_on_low_return_bins_and_roundtrips():
    sampler = PhaseReturnSampler(
        num_envs=16, bin_count=10, horizon=4, gamma=0.96,
        steepness=15.0, explore=0.2, keep=0.1, v_max=4.0, device=torch.device("cpu"),
    )
    phases = torch.cat((torch.full((8,), 0.35), torch.full((8,), 0.85)))
    rewards = torch.cat((torch.full((8,), 0.05), torch.full((8,), 1.0)))
    zeros = torch.zeros(16, dtype=torch.bool)
    for _ in range(4):
        probs = sampler.record(phases, rewards, zeros, zeros)
    assert probs is not None
    assert probs[3] > probs[8]
    assert torch.isclose(probs.sum(), torch.tensor(1.0), atol=1e-6)

    times = sampler.sample_times(torch.full((64,), 2.0))
    assert times.shape == (64,) and (times >= 0).all() and (times <= 2.0).all()

    restored = PhaseReturnSampler(
        num_envs=16, bin_count=10, horizon=4, device=torch.device("cpu"),
    )
    restored.load_state_dict(sampler.state_dict())
    torch.testing.assert_close(restored.probs, sampler.probs)


def test_lie_kinematics_mira_errors_match_and_stay_finite_at_90deg_pitch():
    env = MockHumanoidEnv()
    rep = LieGenCoordRepresentation(env=env)
    (policy, p), (reference, r) = physical_pair(env, count=16)

    state = torch.cat(
        (p[0], p[1], p[4], p[5], p[7].flatten(-2), p[6]), dim=-1
    ).requires_grad_(True)
    rep_feat = rep.represent(state)
    assert rep_feat.shape == (16, rep.rep_state_dim) and torch.isfinite(rep_feat).all()

    s_inv = state.detach().clone()
    s_inv[:, 3:7] = torch_util.exp_map_to_quat(
        torch.tensor([0.0, 0.5 * torch.pi, 0.0]).expand(16, 3)
    )
    s_inv.requires_grad_(True)
    rep.represent(s_inv).sum().backward()
    assert torch.isfinite(s_inv.grad).all()

    bpos, brot = rep.forward_kinematics(p[0], p[1], p[7])
    ref_state = torch.cat((r[0], r[1], r[4], r[5], r[7].flatten(-2), r[6]), dim=-1)
    can_res = rep.canonical_signed_residual(state, ref_state)
    assert can_res.shape == (16, 124) and torch.isfinite(can_res).all()
    can_res.sum().backward()
    assert torch.isfinite(state.grad).all()


def test_circular_trajectory_buffer_respects_dones_and_seams():
    buf = CircularTrajectoryBuffer(
        num_envs=4, capacity=8, state_dim=6, action_dim=2, device=torch.device("cpu")
    )
    for step in range(6):
        s = torch.full((4, 6), float(step))
        a = torch.zeros(4, 2)
        done = torch.tensor([step == 2, False, False, False])
        buf.add(s, a, a, done, torch.zeros(4, dtype=torch.long), torch.full((4,), float(step) * 0.1),
                torch.zeros(4), torch.full((4,), step))
    buf.mark_seam()
    assert buf.dones[:, 5].all()
    seq = buf.sample_sequences(seq_len=3, batch_size=32, return_times=True)
    assert seq is not None
    states_seq, _, times_seq = seq
    diffs = states_seq[:, 1:, 0] - states_seq[:, :-1, 0]
    torch.testing.assert_close(diffs, torch.ones_like(diffs))
    t_diffs = times_seq[:, 1:] - times_seq[:, :-1]
    torch.testing.assert_close(t_diffs, torch.full_like(t_diffs, 0.1))

    # Also test ResidualReplayBuffer wrap-around & sampling
    rbuf = ResidualReplayBuffer(capacity=10, dim=4, device=torch.device("cpu"))
    rbuf.add(torch.arange(24, dtype=torch.float32).reshape(6, 4))
    rbuf.add(torch.arange(24, 56, dtype=torch.float32).reshape(8, 4))
    assert rbuf.size == 10
    samp = rbuf.sample(16)
    assert samp.shape == (16, 4) and torch.isfinite(samp).all()


def test_imagined_velocities_match_live_ticks_across_frame_boundaries(tmp_path):
    env = DeepMimicEnv.__new__(DeepMimicEnv)
    env._engine = SimpleNamespace(get_timestep=lambda: 1 / 30)
    env._enable_phase_obs = env._enable_tar_obs = False
    mock = MockHumanoidEnv()
    rep = LieGenCoordRepresentation(mock)
    # A changing slope makes a one-frame indexing error observable in velocity
    # even when the two interpolated poses agree to floating-point precision.
    frames = torch.zeros(89, 6 + rep.dof_size)
    frames[:, [0, 4, 6]] = torch.sin(torch.arange(len(frames))[:, None] / 5)
    path = tmp_path / "accelerating.pkl"
    Motion(LoopMode.CLAMP, 30, frames).save(path)
    lib = env._motion_lib = MotionLib(str(path), mock._kin_char_model, "cpu")
    starts = torch.arange(76, dtype=torch.int32).repeat(2)
    offsets = torch.cat((torch.zeros(76), torch.full((76,), 1 / 90)))
    ids = torch.zeros_like(starts, dtype=torch.long)
    ref = prefetch_reference_horizon(env, rep, ids, offsets, starts, 12)
    for k in range(1, 13):
        # Compare to SimEnv's absolute tick, not to an incremented float timestamp.
        times = (starts + k) * env._engine.get_timestep() + offsets
        _, _, rv, av, _, dv = lib.calc_motion_frame(ids, times)
        assert torch.equal(ref["ref_motion_times"][k - 1], times)
        assert torch.equal(ref["obs_motion_times"][k], times)
        for key, expected in (("ref_root_vel", rv), ("ref_root_avel", av), ("ref_dof_vel", dv)):
            assert torch.equal(ref[key][k - 1], expected)


# ---------------------------------------------------------------------------
# Carry Velocity & Checkpoint Contracts
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("release_aware", [False, True])
def test_carry_velocity_compares_synced_world_vectors_at_equal_pose(monkeypatch, release_aware):
    env = CarryEnv.__new__(CarryEnv)
    env._kin_char_model = MockHumanoidEnv()._kin_char_model
    env._global_obs = True
    env._num_disc_obs_steps = 1
    env._char_ids = [0]
    env._box_id = 1
    env._box_size = torch.full((3,), 0.4)
    env.tracks_box_velocity = True
    env.grip_release_aware = release_aware
    env._last_grip_frames = torch.tensor([0, 1])
    env._get_motion_times = lambda ids: torch.arange(2) if ids is None else torch.arange(2)[ids]
    (human, _), _ = physical_pair(env, count=2)
    box_pose = torch.tensor([[0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0]]).repeat(2, 1)
    box_vel = torch.tensor([[0.0, 1.0, 0.0], [1.0, 2.0, 3.0]])
    target_vel = torch.tensor([[0.0, -1.0, 0.0], [1.0, 2.0, 3.0]])
    state = torch.cat((box_pose, target_vel, torch.zeros_like(box_vel)), dim=-1)
    env._reference = SimpleNamespace(box=state, frame_at=lambda times: times.long())
    env._engine = SimpleNamespace(
        get_root_pos=lambda _: box_pose[:, :3],
        get_root_rot=lambda _: box_pose[:, 3:7],
        get_root_vel=lambda _: box_vel,
        get_obj_num_bodies=lambda _: 15,
        get_obj_num_dofs=lambda _: 28,
    )
    width = 184 if release_aware else 182
    env.get_disc_obs_space = lambda: spaces.Box(-float("inf"), float("inf"), shape=(width,))
    monkeypatch.setattr(
        ADDEnv, "_compute_policy_disc_obs", lambda self, ids: human if ids is None else human[ids]
    )
    monkeypatch.setattr(
        ADDEnv, "_compute_disc_obs_demo", lambda self, ids, times: human[times.long()]
    )
    policy = env._compute_policy_disc_obs(None)
    reference = env._compute_disc_obs_demo(None, torch.arange(2))
    metrics = ADDPairErrorMetrics(env)
    errors = metrics(policy, reference)
    assert errors.shape == (2, 69)
    torch.testing.assert_close(errors[:, :68], torch.zeros(2, 68), atol=1e-6, rtol=0)
    torch.testing.assert_close(
        errors[:, metrics.feature_slices["box_vel"]].flatten(), torch.tensor([2.0, 0.0])
    )


def test_checkpoint_roundtrip_legacy_v6_stripping_and_strict_guards(tmp_path):
    cfg = small_config()
    cfg_path = tmp_path / "mira.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    agent = build_agent(str(cfg_path), MockHumanoidEnv(), "cpu").eval()
    assert type(agent) is MIRAAgent

    context = {"agent_config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest()}
    agent.set_checkpoint_context(context)
    (policy, _), (reference, _) = physical_pair(agent._env, count=32)

    # Set non-trivial Buckingham scales & mark disc initialized; verify bit-exact roundtrip
    torch.manual_seed(9)
    ddim = agent._model._disc.in_dim
    assert ddim == 124
    scales = torch.exp(torch.randn(ddim) * 0.5)
    agent._model._disc.residual_scale.copy_(scales)
    agent._model._disc.initialized.fill_(True)

    sd = agent.state_dict()
    assert not any(k.startswith(("_dynamics.", "_rep.")) for k in sd)

    ckpt = tmp_path / "mira_ckpt.pt"
    agent.save_checkpoint(ckpt, next_iter=12)
    restored = build_agent(str(cfg_path), MockHumanoidEnv(), "cpu").eval()
    restored.set_checkpoint_context(context)
    restored.resume(ckpt)
    assert restored._iter == 12
    assert bool(restored._model._disc.initialized.item())
    torch.testing.assert_close(
        restored._model._disc.residual_scale,
        agent._model._disc.residual_scale,
        rtol=0, atol=0,
    )
    torch.testing.assert_close(
        agent.calc_disc_reward_from_obs(policy, reference),
        restored.calc_disc_reward_from_obs(policy, reference),
        rtol=0, atol=0,
    )

    # Verify invalid EvenICNNDiscriminator scale buffers (NaN or <= 0) fail loudly
    bad_sd = copy.deepcopy(sd)
    bad_sd["_model._disc.residual_scale"] = torch.full((ddim,), float("nan"))
    with pytest.raises(RuntimeError, match="Invalid EvenICNNDiscriminator buffer"):
        restored.load_state_dict(bad_sd, strict=True)

    bad_sd2 = copy.deepcopy(sd)
    bad_sd2["_model._disc.residual_scale"] = torch.zeros(ddim)
    with pytest.raises(RuntimeError, match="Invalid EvenICNNDiscriminator buffer"):
        restored.load_state_dict(bad_sd2, strict=True)


# ---------------------------------------------------------------------------
# Universal Elevation-Invariant Termination, Auto Scene XY, & Rigid Objects
# ---------------------------------------------------------------------------

def test_soft_termination_is_elevation_invariant_including_negative_z():
    root_pos = torch.tensor([[0.0, 0.0, -0.44], [0.0, 0.0, -0.44]])
    ref_root_pos = torch.tensor([[0.0, 0.0, -0.44], [0.0, 0.0, 0.90]])
    root_rot = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]])
    body_pos = root_pos[:, None, :].expand(2, 15, 3)
    ref_body_pos = ref_root_pos[:, None, :].expand(2, 15, 3)

    prob = compute_soft_termination(
        root_pos=root_pos, root_rot=root_rot, body_pos=body_pos,
        ref_root_pos=ref_root_pos, ref_root_rot=root_rot, ref_body_pos=ref_body_pos,
    )
    assert prob[0].item() < 1e-4
    assert prob[1].item() > 0.99


def test_auto_include_root_xy_detects_scene_geometry():
    flat = MockHumanoidEnv()
    assert not env_has_scene_geometry(flat)
    assert LieGenCoordRepresentation(flat, include_root_xy="auto").include_root_xy is False

    terrain = MockHumanoidEnv()
    terrain._engine = SimpleNamespace(get_timestep=lambda: 1.0 / 30.0, _sim_steps=4, _has_ground_mesh=True)
    assert env_has_scene_geometry(terrain)
    assert LieGenCoordRepresentation(terrain, include_root_xy="auto").include_root_xy is True

    sofa = MockHumanoidEnv()
    sofa._static_object_specs = [{"file": "sofa.usd"}]
    assert env_has_scene_geometry(sofa)
    assert LieGenCoordRepresentation(sofa, include_root_xy="auto").include_root_xy is True


def test_ball_object_adapter_integration_obs_and_residual_action():
    env = MockHumanoidEnv()
    env._ball_id = 1
    env._action_bound_low = torch.full((28,), -2.0)
    env._action_bound_high = torch.full((28,), 2.0)
    env._reference_fps = 60
    env._residual_limit = 0.2
    env._guide = {"commands": torch.linspace(-0.5, 0.5, 28).unsqueeze(0).repeat(10, 1)}

    rep = LieGenCoordRepresentation(env=env, include_root_xy="auto")
    assert isinstance(rep.scene_object, BallObjectAdapter)
    assert rep.include_root_xy is True
    assert rep.full_state_dim == 97 + 6
    assert rep.prediction_dim == 34 + 3

    act = torch.randn(4, 28, requires_grad=True)
    t = torch.tensor([0.0, 1.0 / 60.0, 2.0 / 60.0, 3.0 / 60.0])
    mapped = rep.map_action(act, torch.zeros(4, dtype=torch.long), t, env)
    assert mapped.shape == (4, 28)
    mapped.sum().backward()
    assert torch.isfinite(act.grad).all() and (act.grad.abs() > 0).any()

    state = torch.zeros(4, rep.full_state_dim)
    state[:, 6] = 1.0
    state[:, 13 + 3 : 13 + 14 * 4 : 4] = 1.0
    state[:, 97:100] = torch.tensor([1.2, -0.5, 0.11])
    state.requires_grad_(True)
    pred = torch.randn(4, rep.prediction_dim) * 0.1
    next_state = rep.apply_prediction(state, pred)
    rpos, rrot, _, _, jrot, _ = rep.unpack(next_state)
    bpos, _ = rep.forward_kinematics(rpos, rrot, jrot)
    tail = rep.scene_object.compute_actor_obs_tail(
        rep.unpack_object(next_state), rpos, rrot, bpos, t, env
    )
    assert tail.shape == (4, 6)
    tail.sum().backward()
    assert torch.isfinite(state.grad).all()


def test_box_carry_object_adapter_matches_carry_geometry_and_canonical_residual():
    from util.carry_geometry import CarryGeometry

    env = MockHumanoidEnv()
    env.tracks_box = True
    env.tracks_box_velocity = False
    env.grip_release_aware = False
    env._box_id = 1
    env._box_size = torch.tensor([0.4, 0.3, 0.3])
    env._geometry = CarryGeometry(env._box_size)
    env._box_motion_preview = True
    env._box_preview_steps = 3
    env._reference_centered_action = True
    env._action_preview = 3
    env._action_bound_low = torch.full((28,), -2.0)
    env._action_bound_high = torch.full((28,), 2.0)

    ref_box = torch.zeros(10, 13)
    ref_box[:, 0:3] = torch.tensor([0.5, 0.0, 0.6])
    ref_box[:, 6] = 1.0
    ref_hands = torch.zeros(10, 2, 3)
    ref_hands[:, 0] = torch.tensor([0.5, 0.15, 0.6])
    ref_hands[:, 1] = torch.tensor([0.5, -0.15, 0.6])
    env._reference = SimpleNamespace(
        box=ref_box,
        hand_pos=ref_hands,
        dof_pos=torch.zeros(10, 28),
        frame_at=lambda times: (times * 30.0).round().long().clamp(0, 9),
    )

    rep = LieGenCoordRepresentation(env=env, include_root_xy="auto")
    assert isinstance(rep.scene_object, BoxCarryObjectAdapter)
    assert rep.full_state_dim == 97 + 13
    assert rep.prediction_dim == 34 + 6
    assert rep.canonical_residual_dim == 124 + 12

    (_, p), (_, r) = physical_pair(env, count=8)
    box_state = ref_box[:8].clone()
    box_state[:, 0:3] += 0.05 * torch.randn(8, 3)
    box_state[:, 3:7] = torch_util.exp_map_to_quat(0.1 * torch.randn(8, 3))
    state = torch.cat((p[0], p[1], p[4], p[5], p[7].flatten(-2), p[6], box_state), dim=-1)
    state.requires_grad_(True)

    bpos, _ = rep.forward_kinematics(p[0], p[1], p[7])
    t = torch.zeros(8)
    obs_tail = rep.scene_object.compute_actor_obs_tail(
        rep.unpack_object(state), p[0], p[1], bpos, t, env
    )
    assert obs_tail.shape == (8, 42)
    obs_tail.sum().backward()
    assert torch.isfinite(state.grad).all()

    # Verify BoxCarry extends 124-D canonical residual cleanly to 136-D with Even-ICNN backward
    l0, t0, b_scale = rep.compute_buckingham_scales(env)
    disc_carry = EvenICNNDiscriminator(
        in_dim=rep.canonical_residual_dim,
        hidden_dims=(32, 32),
        residual_scale=b_scale,
        length_scale=l0,
        time_scale=t0,
    )
    assert disc_carry.in_dim == 136
    ref_near = torch.cat((p[0], p[1], p[4], p[5], p[7].flatten(-2), p[6], ref_box[:8]), dim=-1)
    state_g = state.detach().clone().requires_grad_(True)
    res_carry = rep.canonical_signed_residual(state_g, ref_near, env=env)
    assert res_carry.shape == (8, 136) and torch.isfinite(res_carry).all()
    assert (res_carry[:, 124:130].abs().sum(dim=-1) > 0).all()  # box pos & rot residuals nonzero
    rew_carry = disc_carry.forward_reward(res_carry, dt=1.0 / 30.0)
    assert rew_carry.shape == (8,) and (rew_carry > 0).all()
    rew_carry.sum().backward()
    assert torch.isfinite(state_g.grad).all() and (state_g.grad[:, 97:104].abs() > 0).any()

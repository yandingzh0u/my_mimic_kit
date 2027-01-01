"""Welded MIRA contracts: EqL2 Smooth-ICNN Symmetric ADD Discriminator, 124-D World-Link Residual, 68-D NRMSE WM, Muon, ReturnSampler, checkpoints."""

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
from envs.deepmimic_env import DeepMimicEnv
from learning.mira.world_model import prefetch_reference_horizon
from learning.agent_builder import build_agent
from learning.mira import (
    BallObjectAdapter,
    BoxCarryObjectAdapter,
    CircularTrajectoryBuffer,
    HybridMuonAdam,
    LieGenCoordRepresentation,
    MuonOptimizer,
    NullSceneObjectAdapter,
    PhaseReturnSampler,
    SymmetricADDDiscriminator,
    build_equal_grad_scales,
    compute_gaussian_tracking_reward,
    compute_soft_termination,
    env_has_scene_geometry,
    rotmat_to_quat,
    safe_exp_map_to_quat,
    safe_quat_log_diff,
)
from learning.mira_agent import MIRAAgent
from learning.mira_model import (
    DEFAULT_ACTOR_HIDDEN,
    DEFAULT_CRITIC_HIDDEN,
    DEFAULT_DISC_HIDDEN,
    DEFAULT_DYNAMICS_HIDDEN,
    MIRAModel,
    MONOTONE_SCHEMA_VERSION,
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

    def get_num_envs(self):
        return 4


def base_config():
    return yaml.safe_load(CONFIG.read_text())


def small_config():
    cfg = base_config()
    cfg["model"]["actor_hidden_dims"] = [64, 64, 32]
    cfg["model"]["critic_hidden_dims"] = [64, 32]
    cfg["model"]["dynamics_hidden_dims"] = [64, 64, 64]
    cfg["model"]["disc_hidden_dims"] = [64, 32]
    cfg["traj_buffer_size"] = 32
    cfg["wm_horizon"] = 4
    cfg["wm_batch_size"] = 16
    cfg["disc_batch_size"] = 32
    cfg["disc_warmup_steps"] = 64
    cfg["disc_updates_per_iter"] = 4
    cfg["disc_replay_size"] = 512
    cfg["disc_replay_push_per_iter"] = 128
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
        state = (root, rotation, body_rot, body_pos, root_vel, root_ang_vel, dof_vel, joints)
        return None, state

    return sample(), sample()


# ---------------------------------------------------------------------------
# Differentiable SO(3) Kinematics & Pure MIRA Invariants
# ---------------------------------------------------------------------------

def test_differentiable_lie_log_precision_and_rotmat_roundtrip():
    q0 = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    ax = torch.nn.functional.normalize(torch.tensor([[1.0, -2.0, 3.0]]), dim=-1)
    for theta in (1e-4, 1e-3, 0.5, 1.2):
        qp = torch.cat((ax * math.sin(0.5 * theta), torch.tensor([[math.cos(0.5 * theta)]])), dim=-1)
        qm = torch.cat((-ax * math.sin(0.5 * theta), torch.tensor([[math.cos(0.5 * theta)]])), dim=-1)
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

    # rotmat_to_quat exact roundtrip with torch_util.quat_to_matrix
    q_rand = torch_util.exp_map_to_quat(torch.randn(16, 3))
    R = torch_util.quat_to_matrix(q_rand)
    torch.testing.assert_close(torch_util.quat_to_matrix(rotmat_to_quat(R)), R, rtol=1e-5, atol=1e-5)


def test_welded_architecture_defaults_and_world124_invariants():
    torch.manual_seed(7)
    env = MockHumanoidEnv()
    cfg = base_config()
    assert tuple(cfg["model"]["actor_hidden_dims"]) == DEFAULT_ACTOR_HIDDEN == (2048, 1024, 512, 256)
    assert tuple(cfg["model"]["critic_hidden_dims"]) == DEFAULT_CRITIC_HIDDEN == (512, 512, 256)
    assert tuple(cfg["model"]["dynamics_hidden_dims"]) == DEFAULT_DYNAMICS_HIDDEN == (2048, 2048, 2048)
    assert tuple(cfg["model"].get("disc_hidden_dims", DEFAULT_DISC_HIDDEN)) == DEFAULT_DISC_HIDDEN == (256, 256)
    assert "disc_gp_weight" not in cfg["model"]
    assert "disc_activation" not in cfg["model"]
    assert "disc_hidden_dim" not in cfg["model"]
    assert "disc_logit_reg" not in cfg["model"]
    assert "disc_weight_decay" not in cfg
    assert "disc_tau" not in cfg["model"]
    assert "action_bound_weight" not in cfg
    assert "action_rate_weight" not in cfg
    assert float(cfg["disc_lr"]) == pytest.approx(5e-4)

    model = MIRAModel(cfg["model"], env)
    actor_linears = [m for m in model._actor_layers if isinstance(m, torch.nn.Linear)]
    actor_lns = [m for m in model._actor_layers if isinstance(m, torch.nn.LayerNorm)]
    assert [m.out_features for m in actor_linears] == list(DEFAULT_ACTOR_HIDDEN)
    assert len(actor_lns) == len(DEFAULT_ACTOR_HIDDEN)
    assert model._critic_out.out_features == 1
    assert not hasattr(model, "_track_scale")

    disc = model._disc
    assert isinstance(disc, SymmetricADDDiscriminator)
    assert MONOTONE_SCHEMA_VERSION == 78
    assert disc.in_dim == 124
    assert disc._dim_scale.shape == (124,)
    assert disc._dim_scale.square().mean().item() == pytest.approx(1.0, rel=1e-5)
    # Closed-form Equal-L2-Gradient ratio: s_rp / s_bp == (42 / 3)^(1/4)
    assert (disc._dim_scale[0] / disc._dim_scale[3]).item() == pytest.approx((42.0 / 3.0) ** 0.25, rel=1e-5)
    assert (disc._dim_scale[90] / disc._dim_scale[93]).item() == pytest.approx(1.0, rel=1e-5)
    assert disc.hidden_dims == (256, 256)
    assert len(disc.layers) == 2
    assert all(isinstance(lin, torch.nn.Linear) and lin.bias is not None for lin in disc.layers)
    assert isinstance(disc.out, torch.nn.Linear) and disc.out.bias is not None
    # Trainable params exclude frozen DiffNormalizer parameters
    assert len(model.get_disc_params()) == 6  # 2*(W,b) + out*(W,b)

    # 1. Exact global SE(3), antipodal double-cover invariance, and world-link coupling of 124-D residual
    rep = model.dynamics.representation
    (_, p), (_, r) = physical_pair(env, count=12)
    s_a = rep.pack_state(p[0], p[1], p[4], p[5], p[7], p[6])
    s_b = rep.pack_state(r[0], r[1], r[4], r[5], r[7], r[6])

    res_orig = rep.canonical_signed_residual(s_a, s_b)
    assert res_orig.shape == (12, 124) and torch.isfinite(res_orig).all()
    torch.testing.assert_close(
        rep.canonical_signed_residual(s_a, s_a), torch.zeros_like(res_orig), rtol=0, atol=1e-6
    )

    # Pure vertical root translation shifts ALL 15 world-link position deltas identically (no root starvation)
    s_dz = s_a.clone()
    s_dz[:, 2] += 0.25
    res_dz = rep.canonical_signed_residual(s_dz, s_a)
    dp_15 = res_dz[:, :45].reshape(12, 15, 3)
    torch.testing.assert_close(dp_15, dp_15[:, :1, :].expand_as(dp_15), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(dp_15.norm(dim=-1), torch.full((12, 15), 0.25), rtol=1e-5, atol=1e-5)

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

    # Smooth finite gradient flow back into state_a (even at s_a == s_b)
    s_a_grad = s_a.detach().clone().requires_grad_(True)
    disc.reward(rep.canonical_signed_residual(s_a_grad, s_a), dt=1.0 / 30.0).sum().backward()
    assert torch.isfinite(s_a_grad.grad).all()
    assert torch.allclose(s_a_grad.grad, torch.zeros_like(s_a_grad.grad), atol=1e-4)


def test_symmetric_add_disc_theorems_and_reward_properties():
    torch.manual_seed(13)
    disc = SymmetricADDDiscriminator(in_dim=124, hidden_dims=(128, 64))
    opt = torch.optim.Adam(disc.trainable_params(), lr=1e-3)
    scales = torch.linspace(0.05, 4.0, 124)

    for _ in range(80):
        raw_neg = torch.randn(128, 124) * scales
        disc.update_normalizer(raw_neg)
        loss, stats = disc.compute_loss(raw_neg)
        opt.zero_grad()
        loss.backward()
        opt.step()

    disc.initialized.fill_(True)
    assert torch.isfinite(loss)
    torch.testing.assert_close(
        stats["disc_loss"], stats["disc_cls_loss"] + stats["disc_gp"], rtol=1e-6, atol=1e-6
    )
    assert stats["disc_fn"].item() > stats["disc_f0"].item() + 0.3
    assert stats["disc_nm"].item() == pytest.approx(0.0, abs=1e-7)

    # Exact even symmetry f(-x) == f(x), zero exploitation f(x) >= f(0), and real f(0) != b_out
    x_rand = torch.randn(64, 124) * scales
    f_pos = disc.score(disc.normalize(x_rand))
    f_neg = disc.score(disc.normalize(-x_rand))
    f0 = disc.score(disc._x0)
    torch.testing.assert_close(f_pos, f_neg, rtol=1e-5, atol=1e-5)
    assert (f_pos >= f0 - 1e-6).all()
    assert abs(f0.item() - disc.out.bias.item()) > 1e-2

    # Bit-exact isomorphism between positive-sign f(x) = |w|^T h + b and negative-sign D(x) = -b - |w|^T h
    with torch.no_grad():
        x_norm = disc.normalize(x_rand)
        h = x_norm.clamp_min(0.0)
        for lin in disc.layers:
            h = torch.nn.functional.softplus(torch.nn.functional.linear(h, lin.weight.abs(), lin.bias))
        d_iso = torch.nn.functional.linear(h, -disc.out.weight.abs(), -disc.out.bias).squeeze(-1)
        torch.testing.assert_close(f_pos, -d_iso, rtol=1e-6, atol=1e-6)

    # Exact monotonicity & stationary Cauchy-energy reward dt / (1 + E(x)^2)
    dt = 1.0 / 30.0
    x_zero = torch.zeros(1, 124)
    x_small = torch.randn(8, 124) * (0.2 * scales)
    x_large = 3.0 * x_small
    x_huge = 25.0 * x_small
    r_zero = disc.reward(x_zero, dt=dt)
    r_small = disc.reward(x_small, dt=dt)
    r_large = disc.reward(x_large, dt=dt)
    r_huge = disc.reward(x_huge, dt=dt)
    e_small = disc.energy(x_small)
    torch.testing.assert_close(
        e_small, (disc.score(disc.normalize(x_small)) - f0.detach()).clamp_min(0.0), rtol=1e-6, atol=1e-6
    )
    torch.testing.assert_close(r_small, dt / (1.0 + e_small.square()), rtol=1e-6, atol=1e-6)
    assert r_zero.item() == pytest.approx(dt, rel=1e-6, abs=1e-6)
    assert disc.max_step_reward(dt) == pytest.approx(dt, rel=1e-6, abs=1e-6)
    assert (r_zero > r_small).all() and (r_small > r_large).all() and (r_large > r_huge).all() and (r_huge > 0.0).all()

    # Coordinate-wise BPTT reward gradient strictly pushes every signed residual toward 0 (x_k * dr/dx_k <= 0)
    x_probe = x_large.clone().requires_grad_(True)
    disc.reward(x_probe, dt=dt).sum().backward()
    assert torch.isfinite(x_probe.grad).all()
    assert ((x_probe.detach() * x_probe.grad) <= 1e-7).all()
    assert x_probe.grad.norm().item() > 1e-4

    x_ext = x_huge.clone().requires_grad_(True)
    disc.reward(x_ext, dt=dt).sum().backward()
    assert torch.isfinite(x_ext.grad).all() and ((x_ext.detach() * x_ext.grad) <= 1e-7).all()


def test_symmetric_add_disc_non_collapse_and_outlier_sensitivity():
    """Verify Smooth-ICNN (uniform positive-sign |W|h+b Softplus) prevents cone, flat-plane, & outlier collapse."""
    torch.manual_seed(29)
    disc = SymmetricADDDiscriminator(in_dim=7, hidden_dims=(128, 64), num_nonroot=0, dof_dim=0)
    opt = torch.optim.Adam(disc.trainable_params(), lr=2e-3)
    # Channel 0 & 6 lagging (2.0x), channel 1 converged (0.25x)
    aniso = torch.tensor([2.0, 0.25, 1.0, 1.0, 1.2, 0.9, 1.8])
    for _ in range(400):
        raw = (aniso * torch.exp(0.3 * torch.randn(256, 7))).clamp_min(1e-3)
        loss, _ = disc.compute_loss(raw)
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        f0 = disc.score(disc._x0)
        rise = disc.score(torch.eye(7) * 0.5) - f0
    assert (rise[0] / rise[1]).item() > 4.0, f"Expected lagging/converged > 4x, got {(rise[0]/rise[1]).item():.2f}x"
    assert (rise[6] / rise[1]).item() > 3.5, f"Expected dv/rr > 3.5x, got {(rise[6]/rise[1]).item():.2f}x"

    # Anti-flat-plane check: 4x single-frame outlier must receive strictly higher slope (> 1.15x)
    x_small = torch.full((1, 7), 0.5, requires_grad=True)
    x_out = torch.full((1, 7), 0.5)
    x_out[0, 0] = 2.0
    x_out.requires_grad_(True)
    g_small = torch.autograd.grad(disc.score(x_small).sum(), x_small)[0][0, 0].item()
    g_out = torch.autograd.grad(disc.score(x_out).sum(), x_out)[0][0, 0].item()
    assert g_out / max(g_small, 1e-8) > 1.15, f"Expected outlier slope gain > 1.15x, got {g_out/max(g_small,1e-8):.2f}x"

    # Stationary basin at tiny error + strong tracking pull at 0.4x..1.0x error (no deadzone)
    with torch.no_grad():
        r_fine = disc.reward((0.4 * aniso).unsqueeze(0), dt=1.0).item()
        r_mid = disc.reward(aniso.unsqueeze(0), dt=1.0).item()
    assert 0.30 < r_fine < 0.96, f"Expected responsive Cauchy reward at 0.4x in (0.30, 0.96), got {r_fine:.3f}"
    assert 0.05 < r_mid < 0.70, f"Expected strong tracking pull at 1.0x in (0.05, 0.70), got {r_mid:.3f}"

    # Negative per-layer biases must strictly preserve 0% wrong-sign gradients (grad f >= 0) and f(x) >= f(0)
    with torch.no_grad():
        for lin in disc.layers:
            lin.bias.fill_(-2.0)
    x_neg_b = torch.rand(16, 7).requires_grad_(True)
    f_neg_b = disc.score(x_neg_b)
    f0_neg_b = disc.score(disc._x0)
    assert (f_neg_b >= f0_neg_b - 1e-6).all()
    g_neg_b = torch.autograd.grad(f_neg_b.sum(), x_neg_b)[0]
    assert (g_neg_b >= -1e-7).all()

    # Single-expectation GP heavy-tail immunity: 2% extreme 20x outliers must not crush normal-frame energy
    disc_ht = SymmetricADDDiscriminator(in_dim=7, hidden_dims=(64, 32), num_nonroot=0, dof_dim=0)
    opt_ht = torch.optim.Adam(disc_ht.trainable_params(), lr=2e-3)
    for _ in range(150):
        u = torch.rand(256, 1)
        sf = torch.where(u < 0.98, torch.ones_like(u), torch.full_like(u, 20.0))
        raw = torch.randn(256, 7).abs().clamp_min(1e-3) * sf
        loss_ht, _ = disc_ht.compute_loss(raw)
        opt_ht.zero_grad()
        loss_ht.backward()
        opt_ht.step()
    with torch.no_grad():
        e_norm = disc_ht.energy(torch.ones(16, 7)).mean().item()
    assert e_norm > 0.7, f"Expected heavy-tail-immune energy > 0.7, got {e_norm:.3f}"

    # Verify Equal-L2-Gradient scales cover 124-D Humanoid and 136-D BoxCarry cleanly
    s124 = build_equal_grad_scales(124, num_nonroot=14, dof_dim=28)
    s136 = build_equal_grad_scales(136, num_nonroot=14, dof_dim=28)
    assert s124.shape == (124,) and s124.square().mean().item() == pytest.approx(1.0, rel=1e-5)
    assert s136.shape == (136,) and s136.square().mean().item() == pytest.approx(1.0, rel=1e-5)
    assert (s136[124] / s136[0]).item() == pytest.approx(1.0, rel=1e-5)


def test_minimax_disc_update_and_quadrature_nrmse_loss():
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
            motion_offset=torch.zeros(4),
            episode_step=torch.full((4,), step),
        )

    # Replay stores a complete, post-step canonical residual for each transition.
    agent._exp_buffer.reset()
    s_ref = torch.cat((r[0], r[1], r[4], r[5], r[7].flatten(-2), r[6]), dim=-1)
    residuals = agent._rep.canonical_signed_residual(s_all, s_ref)
    for step in range(16):
        sl = slice(step * 4, (step + 1) * 4)
        agent._exp_buffer.record("tracking", residuals[sl])
        agent._exp_buffer.record("disc_valid", torch.ones(4, dtype=torch.bool))
        agent._exp_buffer.inc()

    # 1. _update_wm trains dynamics cleanly; _update_disc updates DiffNormalizer(124) and trains SymmetricADD
    wm_info = agent._update_wm(4)
    assert "wm_loss" in wm_info
    assert not bool(agent._model._disc.initialized.item())

    disc_info = agent._update_disc()
    assert bool(agent._model._disc.initialized.item())
    assert int(agent._model._disc.diff_norm.get_count().item()) == 64
    assert (agent._model._disc.diff_norm.get_abs_mean() != 1.0).any()
    assert agent._disc_replay.size == 64
    assert isinstance(agent._disc_optimizer, torch.optim.Adam)
    for key in ("disc_loss", "disc_cls_loss", "disc_gp", "disc_f0", "disc_fn", "disc_gn", "disc_nm", "disc_w_rp", "disc_w_dv"):
        assert key in disc_info and torch.isfinite(disc_info[key]).all()
    disc_params_after_1 = agent._model.get_disc_params()
    assert len(disc_params_after_1) == 2 * len(agent._model._disc.layers) + 2
    assert all(not param.requires_grad for param in disc_params_after_1)
    assert not agent._model._disc.training

    # Verify a SECOND _update_disc() call actually updates weights (regression guard against empty param list)
    w_before_2 = [p.detach().clone() for p in disc_params_after_1]
    disc_info_2 = agent._update_disc()
    assert torch.isfinite(disc_info_2["disc_loss"])
    assert any((p.detach() - w0).abs().max().item() > 1e-6 for p, w0 in zip(disc_params_after_1, w_before_2))
    assert all(not param.requires_grad for param in agent._model.get_disc_params())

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
    assert "wm_rmse_dof_vel" in wm_metrics and "wm_rmse_joint_ori" in wm_metrics
    assert agent._bryson_weights == {}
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
    g_rew = compute_gaussian_tracking_reward(
        rep=g_agent._rep, state=s_all[:8], body_pos=p[3][:8], body_rot=p[2][:8],
        ref_root_pos=r[0][:8], ref_root_rot=r[1][:8], ref_root_vel=r[4][:8],
        ref_root_avel=r[5][:8], ref_dof_vel=r[6][:8], ref_body_pos=r[3][:8],
        ref_body_rot=r[2][:8], dt=1.0 / 30.0,
    )
    assert g_rew.shape == (8,) and (g_rew > 0.0).all()

    rew = agent._model.eval_reward(residuals[:32], dt=1.0 / 30.0)
    assert rew.shape == (32,) and torch.isfinite(rew).all() and (rew > 0).all()
    rew_zero = agent._model.eval_reward(
        torch.zeros(4, agent._rep.canonical_residual_dim), dt=1.0 / 30.0
    )
    assert (rew_zero > rew.max()).all()

    # 5. Stationary scene object uses same-unit root_* InertialRMS floor (no explosion)
    orig_blocks_fn = agent._rep.state_loss_blocks

    def fake_blocks_with_static_obj(st):
        b = orig_blocks_fn(st)
        b["obj_pos"] = torch.zeros_like(b["root_pos"])
        return b

    def fake_pred_blocks_with_noisy_obj(st):
        b = orig_blocks_fn(st)
        b["obj_pos"] = torch.full_like(b["root_pos"], 0.01)
        return b

    try:
        call_idx = {"n": 0}

        def dispatch_blocks(st):
            call_idx["n"] += 1
            return fake_pred_blocks_with_noisy_obj(st) if call_idx["n"] == 1 else fake_blocks_with_static_obj(st)

        agent._rep.state_loss_blocks = dispatch_blocks
        l_static, _ = agent._compute_wm_loss(inert_seq, gt_s.unsqueeze(1), s0=s0)
        assert torch.isfinite(l_static) and l_static.item() < 1.15
    finally:
        agent._rep.state_loss_blocks = orig_blocks_fn

    # 6. Cosine LR schedule scales actor, critic, wm, and disc cleanly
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
        probs = sampler.record(phases, rewards, zeros, zeros, next_phase=phases)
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


@pytest.mark.parametrize("end_phase, tail_value", [(1.0, 5.), (.01, 2.)])
def test_sampler_bootstraps_at_observed_phase_before_reset(end_phase, tail_value):
    sampler = PhaseReturnSampler(num_envs=4, bin_count=4, horizon=1, gamma=0.5, device="cpu")
    sampler.value.copy_(torch.tensor([2., 4., 6., 8.]))
    # Stay in a bin, cross a boundary at timeout, fail, or clamp/wrap at the end.
    sampler.record(
        torch.tensor([.02, .48, .55, .99]), torch.ones(4),
        terminated=torch.tensor([False, False, True, False]),
        truncated=torch.tensor([False, True, False, True]),
        next_phase=torch.tensor([.04, .51, .57, end_phase]),
    )
    torch.testing.assert_close(sampler.value, torch.tensor([2., 4., 1., tail_value]))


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
        buf.add(s, a, a, done, torch.zeros(4, dtype=torch.long),
                torch.zeros(4), torch.full((4,), step))
    buf.mark_seam()
    assert buf.dones[:, 5].all()
    seq = buf.sample_sequences(seq_len=3, batch_size=32)
    assert seq is not None
    states_seq, _ = seq
    diffs = states_seq[:, 1:, 0] - states_seq[:, :-1, 0]
    torch.testing.assert_close(diffs, torch.ones_like(diffs))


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
# Checkpoint Contracts
# ---------------------------------------------------------------------------

def test_checkpoint_roundtrip_and_strict_guards(tmp_path):
    cfg = small_config()
    cfg_path = tmp_path / "mira.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    agent = build_agent(str(cfg_path), MockHumanoidEnv(), "cpu").eval()
    assert type(agent) is MIRAAgent

    context = {"agent_config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest()}
    agent.set_checkpoint_context(context)
    (_, p), (_, r) = physical_pair(agent._env, count=32)
    s_p = torch.cat((p[0], p[1], p[4], p[5], p[7].flatten(-2), p[6]), dim=-1)
    s_r = torch.cat((r[0], r[1], r[4], r[5], r[7].flatten(-2), r[6]), dim=-1)
    res_pair = agent._rep.canonical_signed_residual(s_p, s_r)

    # Set non-trivial SymmetricADDDiscriminator + DiffNormalizer state; verify bit-exact roundtrip
    torch.manual_seed(9)
    ddim = agent._model._disc.in_dim
    assert ddim == 124
    agent._model._disc.update_normalizer(res_pair)
    agent._model._disc.out.weight.data.fill_(0.05)
    agent._model._disc.out.bias.data.fill_(0.8)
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
        restored._model._disc.diff_norm.get_abs_mean(),
        agent._model._disc.diff_norm.get_abs_mean(),
        rtol=0, atol=0,
    )
    torch.testing.assert_close(
        restored._model._disc.out.weight,
        agent._model._disc.out.weight,
        rtol=0, atol=0,
    )
    torch.testing.assert_close(
        restored._model._disc.out.bias,
        agent._model._disc.out.bias,
        rtol=0, atol=0,
    )
    torch.testing.assert_close(
        agent._model.eval_reward(res_pair, dt=1.0 / 30.0),
        restored._model.eval_reward(res_pair, dt=1.0 / 30.0),
        rtol=0, atol=0,
    )

    # Verify invalid DiffNormalizer buffers fail loudly
    bad_sd = copy.deepcopy(sd)
    bad_sd["_model._disc.diff_norm._mean_abs"] = torch.full((ddim,), float("nan"))
    with pytest.raises(RuntimeError, match="Invalid SymmetricADDDiscriminator DiffNormalizer buffer"):
        restored.load_state_dict(bad_sd, strict=True)

    bad_sd2 = copy.deepcopy(sd)
    bad_sd2["_model._disc.diff_norm._mean_abs"] = torch.zeros(ddim)
    with pytest.raises(RuntimeError, match="Invalid SymmetricADDDiscriminator DiffNormalizer buffer"):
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


def test_box_carry_object_adapter_matches_carry_geometry_and_canonical_residual(monkeypatch):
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
    box_state[:, 7:13] = torch.randn(8, 6)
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

    # Verify BoxCarry extends 124-D -> 136-D canonical residual & SymmetricADDDiscriminator cleanly
    disc_carry = SymmetricADDDiscriminator(
        in_dim=rep.canonical_residual_dim,
        hidden_dims=(64, 32),
        num_nonroot=rep.num_nonroot_joints,
        dof_dim=rep.dof_size,
    )
    assert disc_carry.in_dim == 136
    assert disc_carry._dim_scale.square().mean().item() == pytest.approx(1.0, rel=1e-5)
    assert (disc_carry._dim_scale[124] / disc_carry._dim_scale[0]).item() == pytest.approx(1.0, rel=1e-5)
    ref_near = torch.cat((p[0], p[1], p[4], p[5], p[7].flatten(-2), p[6], ref_box[:8]), dim=-1)
    disc_carry.update_normalizer(torch.randn(32, 136) * 0.1)
    state_g = state.detach().clone().requires_grad_(True)
    res_carry = rep.canonical_signed_residual(state_g, ref_near, env=env)
    assert res_carry.shape == (8, 136) and torch.isfinite(res_carry).all()
    assert (res_carry[:, 124:130].abs().sum(dim=-1) > 0).all()  # box pos & rot residuals nonzero
    # Even when ADD omits velocity, the live transition must include both
    # linear and angular velocity from the simulator, just like BPTT.
    env._motion_ids = torch.zeros(8, dtype=torch.long)
    env._get_motion_times = lambda: t
    env._motion_lib = SimpleNamespace(calc_motion_frame=lambda ids, times: rep.unpack(ref_near))
    monkeypatch.setattr(rep, "pack_from_env", lambda env: state.detach())
    agent = SimpleNamespace(_env=env, _rep=rep, _reward_mode="mira")
    live = MIRAAgent._transition_features(agent, {})
    torch.testing.assert_close(live, res_carry.detach())
    torch.testing.assert_close(live[:, -6:].reshape(8, 2, 3).norm(dim=-1),
                               box_state[:, 7:].reshape(8, 2, 3).norm(dim=-1))
    rew_carry = disc_carry.reward(res_carry, dt=1.0 / 30.0)
    assert rew_carry.shape == (8,) and (rew_carry > 0).all()
    rew_carry.sum().backward()
    assert torch.isfinite(state_g.grad).all() and (state_g.grad[:, 97:104].abs() > 0).any()

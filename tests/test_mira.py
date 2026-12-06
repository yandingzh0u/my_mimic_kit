"""Welded MIRA contracts: monotone CMNN, Lie-GenCoord WM, Muon, ReturnSampler, checkpoints."""

import copy
import hashlib
from pathlib import Path
from types import SimpleNamespace

import gymnasium.spaces as spaces
import pytest
import torch
import yaml

from anim.mjcf_char_model import MJCFCharModel
from envs.add_env import ADDEnv, build_disc_error_groups, compute_disc_obs
from envs.carry_env import CarryEnv
from envs.deepmimic_env import compute_tracking_error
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
    compute_soft_termination,
    env_has_scene_geometry,
    softplus_disc_reward,
)
from learning.mira_agent import MIRAAgent
from learning.mira_model import (
    ADDPairErrorMetrics,
    DEFAULT_ACTOR_HIDDEN,
    DEFAULT_CRITIC_HIDDEN,
    DEFAULT_DYNAMICS_HIDDEN,
    FEATURE_DIM,
    HIDDEN_WIDTHS,
    MIRAModel,
    MixedELU,
    PhysicalErrorNormalizer,
    aggregate_error_metrics,
    positive_diagonal_linear,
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
    cfg["traj_buffer_size"] = 32
    cfg["disc_buffer_size"] = 128
    cfg["disc_batch_size"] = 16
    cfg["disc_updates_per_iter"] = 2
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


def fill_disc_buffers(agent, policy, reference):
    num_envs = agent.get_num_envs()
    steps = policy.shape[0] // num_envs
    agent._exp_buffer.push({
        "disc_obs": policy[: steps * num_envs].reshape(steps, num_envs, -1),
        "disc_obs_demo": reference[: steps * num_envs].reshape(steps, num_envs, -1),
    })
    agent._disc_buffer.push({
        "disc_obs": policy[:32, None],
        "disc_obs_demo": reference[:32, None],
    })


# ---------------------------------------------------------------------------
# Physical Error Geometry & Monotone 1-Lipschitz CMNN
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
    assert features.shape == (64, 64)
    assert (features >= 0).all()
    zero = ADDPairErrorMetrics(env)(policy, policy)
    torch.testing.assert_close(zero, torch.zeros_like(zero), rtol=0, atol=1e-6)
    assert ADDPairErrorMetrics(env)(policy[:0], reference[:0]).shape == (0, 64)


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


def test_aol_layer_nonnegative_and_1_lipschitz():
    layer = positive_diagonal_linear(7, 3)
    effective = layer.weight
    assert torch.isfinite(effective).all() and (effective >= 0).all()
    assert torch.linalg.svdvals(effective.double())[0] <= 1 + 1e-6
    with torch.no_grad():
        layer.parametrizations.weight.original.zero_()
    torch.testing.assert_close(layer.weight, torch.zeros_like(layer.weight))


def test_welded_architecture_defaults_and_monotone_cmnn_invariants():
    env = MockHumanoidEnv()
    cfg = base_config()
    assert tuple(cfg["model"]["actor_hidden_dims"]) == DEFAULT_ACTOR_HIDDEN == (2048, 1024, 512, 256)
    assert tuple(cfg["model"]["critic_hidden_dims"]) == DEFAULT_CRITIC_HIDDEN == (512, 512, 256)
    assert tuple(cfg["model"]["dynamics_hidden_dims"]) == DEFAULT_DYNAMICS_HIDDEN == (2048, 2048, 2048)

    model = MIRAModel(cfg["model"], env)
    actor_linears = [m for m in model._actor_layers if isinstance(m, torch.nn.Linear)]
    actor_lns = [m for m in model._actor_layers if isinstance(m, torch.nn.LayerNorm)]
    assert [m.out_features for m in actor_linears] == list(DEFAULT_ACTOR_HIDDEN)
    assert len(actor_lns) == len(DEFAULT_ACTOR_HIDDEN)

    disc_linears = [m for m in model._disc_energy if isinstance(m, torch.nn.Linear)]
    assert [(m.in_features, m.out_features) for m in disc_linears] == [
        (64, HIDDEN_WIDTHS[0]),
        (*HIDDEN_WIDTHS,),
        (HIDDEN_WIDTHS[1], 1),
    ]
    assert all(isinstance(model._disc_energy[i], MixedELU) for i in (1, 3))
    assert all((m.weight >= 0).all() for m in disc_linears)
    assert all(torch.linalg.svdvals(m.weight.double())[0] <= 1 + 1e-6 for m in disc_linears)
    assert sum(p.numel() for p in model.get_disc_params()) == 198699


def test_disc_updates_preserve_strict_monotonicity_and_1_lipschitz_reward():
    torch.manual_seed(47)
    env = MockHumanoidEnv()
    agent = MIRAAgent(small_config(), env, "cpu")
    (policy, _), (reference, _) = physical_pair(env)
    fill_disc_buffers(agent, policy, reference)

    for _ in range(4):
        stats = agent._update_disc()
        assert all(torch.isfinite(v).all() for v in stats.values())

    agent.eval()
    before = torch.rand(64, FEATURE_DIM) * 20.0
    after = before * 0.9
    with torch.no_grad():
        s0 = agent._model.eval_disc(before).squeeze(-1)
        s1 = agent._model.eval_disc(after).squeeze(-1)
        r0 = softplus_disc_reward(s0, margin=agent._bptt_reward_margin)
        r1 = softplus_disc_reward(s1, margin=agent._bptt_reward_margin)
    assert (s1 >= s0 - 1e-6).all()
    assert (r1 >= r0 - 1e-6).all()

    x = before.clone().requires_grad_(True)
    logits = agent._model.eval_disc(x).squeeze(-1)
    grad = torch.autograd.grad(logits.sum(), x)[0]
    assert (grad <= 1e-7).all()
    assert (grad.norm(dim=-1) <= 1.0 + 5e-6).all()

    rew = agent.calc_disc_reward_from_obs(policy, reference)
    assert rew.shape == (64,) and torch.isfinite(rew).all() and (rew > 0).all()
    assert agent.calc_disc_reward_from_obs(policy[:0], reference[:0]).shape == (0,)


def test_physical_normalizer_group_rms_scaling():
    env = MockHumanoidEnv()
    agent = MIRAAgent(small_config(), env, "cpu").eval()
    (policy, _), (reference, _) = physical_pair(env, count=64)
    features = agent._model.pair_to_error_metrics(policy, reference)
    norm = agent._disc_obs_norm
    norm.record(features[:17])
    norm.record(features[17:])
    norm.update()
    expected_scales = aggregate_error_metrics(features).mean(0)
    torch.testing.assert_close(norm.get_abs_mean(), expected_scales, rtol=2e-6, atol=1e-6)
    normalized = norm.normalize(features)
    torch.testing.assert_close(norm.unnormalize(normalized), features, rtol=2e-6, atol=1e-6)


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
    # Feed low rewards in bin 3 (phase ~0.35) and high rewards in bin 8 (phase ~0.85)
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

    # Verify exact +/-90 deg pitch inversion has finite gradient (no atan2 gimbal lock)
    s_inv = state.detach().clone()
    s_inv[:, 3:7] = torch_util.exp_map_to_quat(
        torch.tensor([0.0, 0.5 * torch.pi, 0.0]).expand(16, 3)
    )
    s_inv.requires_grad_(True)
    rep.represent(s_inv).sum().backward()
    assert torch.isfinite(s_inv.grad).all()

    # Verify differentiable 64-D MIRA errors match ADDPairErrorMetrics
    bpos, brot = rep.forward_kinematics(p[0], p[1], p[7])
    diff_err = rep.compute_mira_error_metrics(
        state=state, body_pos=bpos, body_rot=brot,
        ref_root_pos=r[0], ref_root_vel=r[4], ref_root_avel=r[5],
        ref_dof_vel=r[6], ref_body_pos=r[3], ref_body_rot=r[2],
    )
    exact_err = ADDPairErrorMetrics(env)(policy, reference)
    torch.testing.assert_close(diff_err, exact_err, rtol=1e-3, atol=5e-4)
    diff_err.sum().backward()
    assert torch.isfinite(state.grad).all()


def test_circular_trajectory_buffer_respects_dones_and_seams():
    buf = CircularTrajectoryBuffer(
        num_envs=4, capacity=8, state_dim=6, action_dim=2, device=torch.device("cpu")
    )
    for step in range(6):
        s = torch.full((4, 6), float(step))
        a = torch.zeros(4, 2)
        done = torch.tensor([step == 2, False, False, False])
        buf.add(s, a, a, done, torch.zeros(4, dtype=torch.long), torch.zeros(4))
    buf.mark_seam()
    assert buf.dones[:, 5].all()
    seq = buf.sample_sequences(seq_len=3, batch_size=32)
    assert seq is not None
    states_seq, _ = seq
    # Every sampled 3-step sequence must have strictly consecutive step indices (+1, +1)
    diffs = states_seq[:, 1:, 0] - states_seq[:, :-1, 0]
    torch.testing.assert_close(diffs, torch.ones_like(diffs))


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
    features = agent._model.pair_to_error_metrics(policy, reference)
    agent._disc_obs_norm.record(features[:17])

    # Verify zero duplicate alias keys in new state_dict
    sd = agent.state_dict()
    assert not any(k.startswith(("_dynamics.", "_rep.")) for k in sd)

    # Save & resume full training checkpoint
    ckpt = tmp_path / "mira_ckpt.pt"
    agent.save_checkpoint(ckpt, next_iter=12)
    restored = build_agent(str(cfg_path), MockHumanoidEnv(), "cpu").eval()
    restored.set_checkpoint_context(context)
    restored.resume(ckpt)
    assert restored._iter == 12
    torch.testing.assert_close(
        agent.calc_disc_reward_from_obs(policy, reference),
        restored.calc_disc_reward_from_obs(policy, reference),
        rtol=0, atol=0,
    )

    # Verify legacy v6 duplicate alias keys are transparently stripped on load_state_dict
    legacy_sd = copy.deepcopy(sd)
    legacy_sd["_dynamics.state_norm.mean"] = sd["_model.dynamics.state_norm.mean"].clone()
    legacy_sd["_rep.local_rotation"] = sd["_model.dynamics.representation.local_rotation"].clone()
    restored.load_state_dict(legacy_sd, strict=True)

    # Verify invalid CMNN weights & non-zero disc_grad_penalty fail loudly
    bad_sd = copy.deepcopy(sd)
    bad_sd["_model._disc_energy.4.parametrizations.weight.original"][0, 0] = float("nan")
    with pytest.raises(RuntimeError, match="Invalid CMNN weight"):
        restored.load_state_dict(bad_sd, strict=True)

    bad_cfg = copy.deepcopy(cfg)
    bad_cfg["disc_grad_penalty"] = 2.0
    with pytest.raises(ValueError, match="disc_grad_penalty=0"):
        MIRAAgent(bad_cfg, MockHumanoidEnv(), "cpu")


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
    # Exact tracking at z = -0.44 (Jump Down lower ledge) must NOT falsely terminate.
    assert prob[0].item() < 1e-4
    # Large relative deviation from reference MUST terminate smoothly.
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

    # Verify differentiable residual action mapping matches CMUSoccerEnv
    act = torch.randn(4, 28, requires_grad=True)
    t = torch.tensor([0.0, 1.0 / 60.0, 2.0 / 60.0, 3.0 / 60.0])
    mapped = rep.map_action(act, torch.zeros(4, dtype=torch.long), t, env)
    assert mapped.shape == (4, 28)
    mapped.sum().backward()
    assert torch.isfinite(act.grad).all() and (act.grad.abs() > 0).any()

    # Verify differentiable ball state integration and 6-D actor obs tail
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


def test_box_carry_object_adapter_matches_carry_geometry_and_stays_finite():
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

    (_, p), (_, r) = physical_pair(env, count=8)
    box_state = ref_box[:8].clone()
    box_state[:, 0:3] += 0.05 * torch.randn(8, 3)
    box_state[:, 3:7] = torch_util.exp_map_to_quat(0.1 * torch.randn(8, 3))
    state = torch.cat((p[0], p[1], p[4], p[5], p[7].flatten(-2), p[6], box_state), dim=-1)
    state.requires_grad_(True)

    bpos, brot = rep.forward_kinematics(p[0], p[1], p[7])
    t = torch.zeros(8)
    err = rep.compute_mira_error_metrics(
        state=state, body_pos=bpos, body_rot=brot,
        ref_root_pos=r[0], ref_root_vel=r[4], ref_root_avel=r[5],
        ref_dof_vel=r[6], ref_body_pos=r[3], ref_body_rot=r[2],
        motion_time=t, env=env,
    )
    assert err.shape == (8, 68)
    exact_carry = env._geometry(
        box_state[:, :7], ref_box[:8, :7],
        bpos[:, rep.scene_object.hand_ids], ref_hands[:8],
    )
    torch.testing.assert_close(err[:, 64:68], exact_carry, rtol=1e-3, atol=5e-4)

    obs_tail = rep.scene_object.compute_actor_obs_tail(
        rep.unpack_object(state), p[0], p[1], bpos, t, env
    )
    # 3 (rel pos) + 6 (rot) + 3 (vel) + 3 (avel) + 3 (ref delta) + 6 (res rot) + 6 (hands) + 6 (ref hands delta) + 6 (preview) = 42
    assert obs_tail.shape == (8, 42)
    (err.sum() + obs_tail.sum()).backward()
    assert torch.isfinite(state.grad).all()


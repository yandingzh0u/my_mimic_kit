"""Differentiable dynamics model, trajectory buffer, soft termination, and GAE."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

import anim.motion as motion
from learning.mira.lie_kinematics import (
    LieGenCoordRepresentation,
    safe_abs,
    safe_norm,
    safe_quat_geodesic_angle,
)
from learning.mira.muon import build_ln_gelu_mlp


class RunningNorm(nn.Module):
    """Online mean/std normalizer for world-model inputs."""

    def __init__(self, dim: int, eps: float = 1e-2, clip: float = 10.0):
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.clip = float(clip)
        self.register_buffer("mean", torch.zeros(self.dim))
        self.register_buffer("var", torch.ones(self.dim))
        self.register_buffer("std", torch.ones(self.dim))
        self.register_buffer("count", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        flat = x.reshape(-1, self.dim).float()
        n = flat.shape[0]
        if n == 0:
            return
        batch_mean = flat.mean(dim=0)
        batch_var = flat.var(dim=0, unbiased=False)
        old_n = int(self.count.item())
        new_n = old_n + n
        if old_n == 0:
            self.mean.copy_(batch_mean)
            self.var.copy_(batch_var)
        else:
            delta = batch_mean - self.mean
            self.mean.add_(delta * (float(n) / float(new_n)))
            m2 = (
                self.var * old_n
                + batch_var * n
                + delta.square() * (float(old_n) * float(n) / float(new_n))
            )
            self.var.copy_(m2 / float(new_n))
        self.std.copy_(torch.sqrt(self.var.clamp_min(0.0) + 1e-8).clamp_min(self.eps))
        self.count.fill_(new_n)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / self.std).clamp(-self.clip, self.clip)


class DynamicsModel(nn.Module):
    """Differentiable Lie-GenCoord world model: ``(state, action) -> next_state``."""

    def __init__(
        self,
        representation: LieGenCoordRepresentation,
        action_dim: int,
        hidden_dims: Tuple[int, ...] = (2048, 2048, 2048),
    ):
        super().__init__()
        self.representation = representation
        self.action_dim = int(action_dim)
        self.state_norm = RunningNorm(representation.rep_state_dim)
        self.action_norm = RunningNorm(self.action_dim)
        self.mlp = build_ln_gelu_mlp(
            representation.rep_state_dim + self.action_dim,
            hidden_dims,
            representation.prediction_dim,
        )
        nn.init.uniform_(self.mlp[-1].weight, -1e-3, 1e-3)
        nn.init.zeros_(self.mlp[-1].bias)

    @torch.no_grad()
    def update_normalization(self, states: torch.Tensor, actions: torch.Tensor) -> None:
        self.state_norm.update(self.representation.represent(states))
        self.action_norm.update(actions)

    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        use_amp: bool = True,
    ) -> torch.Tensor:
        rep_state = self.representation.represent(state)
        x = torch.cat((self.state_norm(rep_state), self.action_norm(action)), dim=-1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp and x.is_cuda):
            pred = self.mlp(x).float()
        return self.representation.apply_prediction(state, pred)


class CircularTrajectoryBuffer:
    """Per-env circular GPU trajectory buffer with done-free window sampling."""

    def __init__(
        self,
        num_envs: int,
        capacity: int,
        state_dim: int,
        action_dim: int,
        device: torch.device,
    ):
        self.num_envs = int(num_envs)
        self.capacity = int(capacity)
        self.device = device
        self.ptr = 0
        self.size = 0

        self.states = torch.zeros((num_envs, capacity, state_dim), device=device, dtype=torch.float32)
        self.actions = torch.zeros((num_envs, capacity, action_dim), device=device, dtype=torch.float32)
        self.prev_actions = torch.zeros((num_envs, capacity, action_dim), device=device, dtype=torch.float32)
        self.dones = torch.ones((num_envs, capacity), device=device, dtype=torch.bool)
        self.motion_ids = torch.zeros((num_envs, capacity), device=device, dtype=torch.long)
        self.motion_times = torch.zeros((num_envs, capacity), device=device, dtype=torch.float32)
        self.motion_offsets = torch.zeros_like(self.motion_times)
        self.episode_steps = torch.zeros((num_envs, capacity), device=device, dtype=torch.int32)

    @torch.no_grad()
    def add(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
        done: torch.Tensor,
        motion_id: torch.Tensor,
        motion_time: torch.Tensor,
        motion_offset: torch.Tensor,
        episode_step: torch.Tensor,
    ) -> None:
        idx = self.ptr
        self.states[:, idx].copy_(state)
        self.actions[:, idx].copy_(action)
        self.prev_actions[:, idx].copy_(prev_action)
        self.dones[:, idx].copy_(done.bool())
        self.motion_ids[:, idx].copy_(motion_id)
        self.motion_times[:, idx].copy_(motion_time)
        self.motion_offsets[:, idx].copy_(motion_offset)
        self.episode_steps[:, idx].copy_(episode_step)
        self.ptr = (idx + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1

    def mark_seam(self) -> None:
        """Mark the most recent slot done so full env resets never bridge across windows."""
        if self.size > 0:
            last_idx = (self.ptr - 1) % self.capacity
            self.dones[:, last_idx] = True

    def _valid_sequence_mask(self, seq_len: int) -> torch.Tensor:
        T = self.size
        if T < seq_len:
            return torch.zeros((self.num_envs, max(T, 1)), device=self.device, dtype=torch.bool)

        if self.size < self.capacity:
            dones = self.dones[:, :T]
            valid = torch.ones((self.num_envs, T - seq_len + 1), device=self.device, dtype=torch.bool)
            for k in range(seq_len - 1):
                valid &= ~dones[:, k : T - seq_len + 1 + k]
            return valid

        dones = self.dones
        valid = torch.ones((self.num_envs, self.capacity), device=self.device, dtype=torch.bool)
        t_idx = torch.arange(self.capacity, device=self.device)
        for k in range(seq_len - 1):
            step_idx = (t_idx + k) % self.capacity
            valid &= ~dones[:, step_idx]
            seam = ((step_idx + 1) % self.capacity) == self.ptr
            valid[:, seam] = False
        return valid

    @torch.no_grad()
    def sample_sequences(
        self, seq_len: int, batch_size: int, return_times: bool = False
    ):
        """Sample done-free ``(states, actions[, motion_times])`` windows of shape ``(B, seq_len, ...)``."""
        valid = self._valid_sequence_mask(seq_len)
        valid_indices = valid.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        if valid_indices.numel() == 0:
            return None
        choice = valid_indices[torch.randint(valid_indices.numel(), (batch_size,), device=self.device)]
        width = valid.shape[1]
        env_idx = choice // width
        start_t = choice % width
        offsets = torch.arange(seq_len, device=self.device).unsqueeze(0)
        time_idx = (start_t.unsqueeze(1) + offsets) % self.capacity
        env_grid = env_idx.unsqueeze(1).expand(-1, seq_len)
        if return_times:
            return (
                self.states[env_grid, time_idx],
                self.actions[env_grid, time_idx],
                self.motion_times[env_grid, time_idx],
            )
        return self.states[env_grid, time_idx], self.actions[env_grid, time_idx]

    @torch.no_grad()
    def sample_starts(self, batch_size: int) -> Dict[str, torch.Tensor]:
        """Sample starting states for imagined BPTT rollouts."""
        env_idx = torch.randint(self.num_envs, (batch_size,), device=self.device)
        t_idx = torch.randint(self.size, (batch_size,), device=self.device)
        return {
            "state": self.states[env_idx, t_idx],
            "prev_action": self.prev_actions[env_idx, t_idx],
            "motion_id": self.motion_ids[env_idx, t_idx],
            "motion_offset": self.motion_offsets[env_idx, t_idx],
            "episode_step": self.episode_steps[env_idx, t_idx],
        }


def compute_soft_termination(
    root_pos: torch.Tensor,
    root_rot: torch.Tensor,
    body_pos: torch.Tensor,
    ref_root_pos: torch.Tensor,
    ref_root_rot: torch.Tensor,
    ref_body_pos: torch.Tensor,
    pose_termination_dist: float = 1.0,
    termination_softness: float = 0.05,
) -> torch.Tensor:
    """Pure reference-relative smooth sigmoid termination (elevation-invariant).

    Triggers smoothly whenever the character deviates too far from the
    reference trajectory in max body position, relative vertical height,
    or upright orientation — with zero hardcoded floor coordinates.
    """
    body_err = safe_norm(body_pos - ref_body_pos, dim=-1).max(dim=-1).values
    height_err = safe_abs(root_pos[..., 2] - ref_root_pos[..., 2])
    up_z = 1.0 - 2.0 * (root_rot[..., 0].square() + root_rot[..., 1].square())
    ref_up_z = 1.0 - 2.0 * (ref_root_rot[..., 0].square() + ref_root_rot[..., 1].square())
    tilt_err = safe_abs(up_z - ref_up_z)

    norm_err = torch.maximum(
        body_err / max(pose_termination_dist, 1e-3),
        torch.maximum(height_err / 0.5, tilt_err / 0.8),
    )
    return torch.sigmoid((norm_err - 1.0) / max(termination_softness, 1e-4))


def compute_gae_returns(
    values: torch.Tensor,
    last_value: torch.Tensor,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    lam: float,
) -> torch.Tensor:
    """Soft-done GAE returns ``(H, B)`` for critic fitting on imagined rollouts."""
    horizon = values.shape[0]
    returns = torch.empty_like(values)
    adv = torch.zeros_like(last_value)
    next_val = last_value
    for t in range(horizon - 1, -1, -1):
        not_done = 1.0 - dones[t]
        delta = rewards[t] + not_done * gamma * next_val - values[t]
        adv = delta + not_done * gamma * lam * adv
        returns[t] = adv + values[t]
        next_val = values[t]
    return returns


@torch.no_grad()
def prefetch_reference_horizon(
    env,
    rep: LieGenCoordRepresentation,
    motion_ids: torch.Tensor,
    motion_offsets: torch.Tensor,
    episode_steps: torch.Tensor,
    horizon: int,
) -> Dict[str, torch.Tensor]:
    """Vectorized fetch of reference frames and target obs across steps ``0..horizon``."""
    B = motion_ids.shape[0]
    dt = rep.dt
    mlib = env._motion_lib

    # Adding dt to a rounded replay timestamp can select the previous velocity
    # sample. Reconstruct the simulator clock before converting ticks to seconds.
    ticks = torch.arange(horizon + 1, device=motion_ids.device, dtype=episode_steps.dtype)
    obs_mt = env.motion_times_at_steps(motion_offsets, episode_steps + ticks[:, None])
    obs_mid = motion_ids.unsqueeze(0).expand(horizon + 1, B)
    mt_steps, mid_steps = obs_mt[1:], obs_mid[1:]

    flat_ids = mid_steps.reshape(-1)
    flat_times = mt_steps.reshape(-1)
    r_pos, r_rot, r_vel, r_avel, j_rot, d_vel = mlib.calc_motion_frame(flat_ids, flat_times)
    b_pos, b_rot = rep.forward_kinematics(r_pos, r_rot, j_rot)

    motion_lens = mlib.get_motion_length(flat_ids)
    loop_modes = mlib.get_motion_loop_mode(flat_ids)
    clip_end = (flat_times >= motion_lens) & (loop_modes != motion.LoopMode.WRAP.value)

    out: Dict[str, torch.Tensor] = {
        "ref_root_pos": r_pos.reshape(horizon, B, 3),
        "ref_root_rot": r_rot.reshape(horizon, B, 4),
        "ref_root_vel": r_vel.reshape(horizon, B, 3),
        "ref_root_avel": r_avel.reshape(horizon, B, 3),
        "ref_joint_rot": j_rot.reshape(horizon, B, rep.num_nonroot_joints, 4),
        "ref_dof_vel": d_vel.reshape(horizon, B, rep.dof_size),
        "ref_body_pos": b_pos.reshape(horizon, B, rep.num_joints, 3),
        "ref_body_rot": b_rot.reshape(horizon, B, rep.num_joints, 4),
        "clip_end": clip_end.reshape(horizon, B),
        "ref_motion_times": mt_steps,
        "obs_motion_times": obs_mt,
    }
    if rep.scene_object.tracks_canonical_body:
        ref_obj = rep.scene_object.ref_state_at(flat_times, env)
        if ref_obj is not None:
            out["ref_obj_state"] = ref_obj.reshape(horizon, B, -1)

    if env._enable_phase_obs:
        out["obs_phase"] = mlib.calc_motion_phase(
            obs_mid.reshape(-1), obs_mt.reshape(-1)
        ).reshape(horizon + 1, B)

    if env._enable_tar_obs:
        K = int(env._tar_obs_steps.shape[0])
        tar_dt = env._tar_obs_steps.float() * dt
        tar_times = obs_mt.unsqueeze(-1) + tar_dt.view(1, 1, K)
        tar_ids = obs_mid.unsqueeze(-1).expand(horizon + 1, B, K)
        tr_pos, tr_rot, _, _, tj_rot, _ = mlib.calc_motion_frame(
            tar_ids.reshape(-1), tar_times.reshape(-1)
        )
        tb_pos, _ = rep.forward_kinematics(tr_pos, tr_rot, tj_rot)
        out["tar_root_pos"] = tr_pos.reshape(horizon + 1, B, K, 3)
        out["tar_root_rot"] = tr_rot.reshape(horizon + 1, B, K, 4)
        out["tar_joint_rot"] = tj_rot.reshape(horizon + 1, B, K, rep.num_nonroot_joints, 4)
        if rep.key_body_ids.numel() > 0:
            out["tar_key_pos"] = tb_pos[..., rep.key_body_ids, :].reshape(
                horizon + 1, B, K, rep.key_body_ids.numel(), 3
            )

    return out


def compute_gaussian_tracking_reward(
    rep: LieGenCoordRepresentation,
    state: torch.Tensor,
    body_pos: torch.Tensor,
    body_rot: torch.Tensor,
    ref_root_pos: torch.Tensor,
    ref_root_rot: torch.Tensor,
    ref_root_vel: torch.Tensor,
    ref_root_avel: torch.Tensor,
    ref_dof_vel: torch.Tensor,
    ref_body_pos: torch.Tensor,
    ref_body_rot: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    """SuperMimic handcrafted Gaussian-kernel differentiable tracking reward."""
    root_pos, root_rot, root_vel, root_avel, _, dof_vel = rep.unpack(state)

    root_pos_sq = torch.sum((root_pos - ref_root_pos).square(), dim=-1)
    root_rot_sq = safe_quat_geodesic_angle(root_rot, ref_root_rot).square()

    rel_body_pos = body_pos - root_pos.unsqueeze(-2)
    ref_rel_body_pos = ref_body_pos - ref_root_pos.unsqueeze(-2)
    body_pos_sq = torch.sum((rel_body_pos - ref_rel_body_pos).square(), dim=-1).mean(dim=-1)
    body_rot_sq = safe_quat_geodesic_angle(body_rot, ref_body_rot).square().mean(dim=-1)

    root_vel_sq = torch.sum((root_vel - ref_root_vel).square(), dim=-1)
    root_avel_sq = torch.sum((root_avel - ref_root_avel).square(), dim=-1)
    dof_vel_sq = (dof_vel - ref_dof_vel).square().mean(dim=-1)

    r = (
        0.5 * torch.exp(-root_pos_sq / (0.3 ** 2))
        + 0.5 * torch.exp(-root_rot_sq / (0.4 ** 2))
        + 1.0 * torch.exp(-body_pos_sq / (0.3 ** 2))
        + 1.0 * torch.exp(-body_rot_sq / (0.4 ** 2))
        + 0.5 * torch.exp(-root_vel_sq / (1.0 ** 2))
        + 0.5 * torch.exp(-root_avel_sq / (3.14 ** 2))
        + 1.0 * torch.exp(-dof_vel_sq / (3.14 ** 2))
    )
    return float(dt) * r


def compute_gaussian_tracking_reward_from_metrics(
    metrics: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    """Exact SuperMimic Gaussian tracking reward evaluated from 64-D error metrics."""
    root_pos_sq = metrics[..., 0].square()
    root_rot_sq = metrics[..., 1].square()
    body_pos_sq = metrics[..., 2:16].square().sum(dim=-1) / 15.0
    body_rot_sq = (root_rot_sq + metrics[..., 16:30].square().sum(dim=-1)) / 15.0
    dof_vel_sq = metrics[..., 30:58].square().mean(dim=-1)
    root_vel_sq = metrics[..., 58:61].square().sum(dim=-1)
    root_avel_sq = metrics[..., 61:64].square().sum(dim=-1)

    r = (
        0.5 * torch.exp(-root_pos_sq / (0.3 ** 2))
        + 0.5 * torch.exp(-root_rot_sq / (0.4 ** 2))
        + 1.0 * torch.exp(-body_pos_sq / (0.3 ** 2))
        + 1.0 * torch.exp(-body_rot_sq / (0.4 ** 2))
        + 0.5 * torch.exp(-root_vel_sq / (1.0 ** 2))
        + 0.5 * torch.exp(-root_avel_sq / (3.14 ** 2))
        + 1.0 * torch.exp(-dof_vel_sq / (3.14 ** 2))
    )
    return float(dt) * r

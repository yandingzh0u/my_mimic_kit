"""Differentiable Lie-GenCoord world model, replay buffer, and reward bridges.

Ports SuperMimic's core differentiable world-model + BPTT mechanics directly
onto MimicKit's native 15-body / 28-DoF humanoid (supporting both 1-DoF hinge
and 3-DoF spherical joints via SO(3) exponential-map integration + KinCharModel
forward kinematics) with zero external mjlab/rsl_rl/tensordict dependencies.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import anim.kin_char_model as kin_char_model
import anim.motion as motion
import util.torch_util as torch_util


# ---------------------------------------------------------------------------
# Smooth, NaN-free differentiable primitives (all quaternions in MimicKit xyzw)
# ---------------------------------------------------------------------------

def safe_norm(x: torch.Tensor, dim: int = -1, keepdim: bool = False,
              eps: float = 1e-8) -> torch.Tensor:
    return torch.sqrt(torch.sum(x * x, dim=dim, keepdim=keepdim) + eps)


def safe_abs(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return torch.sqrt(x * x + eps)


def safe_exp_map_to_quat(rot_vec: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Smooth SO(3) exponential map -> unit xyzw quaternion with finite grad at 0.

    Uses PyTorch's ``sinc(x) = sin(pi * x) / (pi * x)`` so
    ``sin(theta / 2) / theta = 0.5 * sinc(theta / (2 * pi))`` never divides by 0.
    """
    theta = torch.sqrt(torch.sum(rot_vec * rot_vec, dim=-1, keepdim=True) + eps)
    half_theta = 0.5 * theta
    scale = 0.5 * torch.sinc(theta / (2.0 * math.pi))
    xyz = rot_vec * scale
    w = torch.cos(half_theta)
    return F.normalize(torch.cat((xyz, w), dim=-1), dim=-1)


def safe_axis_angle_to_quat(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Convert unit axis (..., 3) and angle (...) -> unit xyzw quaternion."""
    half = 0.5 * angle.unsqueeze(-1)
    xyz = axis * torch.sin(half)
    w = torch.cos(half)
    return F.normalize(torch.cat((xyz, w), dim=-1), dim=-1)


def safe_quat_geodesic_angle(q1: torch.Tensor, q2: torch.Tensor,
                             eps: float = 1e-8) -> torch.Tensor:
    """Smooth geodesic rotation angle in [0, pi] between xyzw quaternions."""
    dq = torch_util.quat_mul(torch_util.quat_conjugate(q1), q2)
    v_norm = torch.sqrt(torch.sum(dq[..., :3] * dq[..., :3], dim=-1) + eps)
    w_abs = torch.sqrt(dq[..., 3] * dq[..., 3] + eps)
    return 2.0 * torch.atan2(v_norm, w_abs)


def quat_to_tan_norm_diff(q: torch.Tensor) -> torch.Tensor:
    """Pure-PyTorch differentiable 6D (tan, norm) rotation from xyzw quaternion."""
    x, y, z, w = q.unbind(-1)
    # Column 0 (rotate [1, 0, 0]) and Column 2 (rotate [0, 0, 1]) of R(q)
    tx = 1.0 - 2.0 * (y * y + z * z)
    ty = 2.0 * (x * y + z * w)
    tz = 2.0 * (x * z - y * w)
    nx = 2.0 * (x * z + y * w)
    ny = 2.0 * (y * z - x * w)
    nz = 1.0 - 2.0 * (x * x + y * y)
    return torch.stack((tx, ty, tz, nx, ny, nz), dim=-1)


def calc_heading_quat_inv_diff(q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Smooth inverse yaw quaternion around +Z from xyzw quaternion."""
    # Forward x-axis rotated by q: (1 - 2(y^2+z^2), 2(xy+zw), ...)
    x, y, z, w = q.unbind(-1)
    fx = 1.0 - 2.0 * (y * y + z * z)
    fy = 2.0 * (x * y + z * w)
    yaw = torch.atan2(fy, fx + eps * (fx == 0).to(fx.dtype))
    half = -0.5 * yaw
    zeros = torch.zeros_like(half)
    return torch.stack((zeros, zeros, torch.sin(half), torch.cos(half)), dim=-1)


def softplus_disc_reward(logits: torch.Tensor, max_val: float = 9.21034,
                         margin: float = 0.0) -> torch.Tensor:
    """Exact differentiable form of ``-log(clamp_min(1 - sigmoid(d), 1e-4))``.

    With ``margin > 0``, ``softplus(d + margin)`` remains strictly positive,
    strictly monotone (``d/dz <= 0``), and strictly 1-Lipschitz
    (``||d/dz||_2 <= 1``) while preventing exponential gradient vanishing
    on high-error frames where ``d < -1.5``.
    """
    return F.softplus(logits + margin).clamp_max(max_val + max(margin, 0.0))


# ---------------------------------------------------------------------------
# SuperMimic Newton-Schulz Muon Optimizer (exact match_rms_adamw formula)
# ---------------------------------------------------------------------------

def _zeropower_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.T
    return x.to(g.dtype)


class MuonOptimizer(torch.optim.Optimizer):
    """Lightweight pure-PyTorch Muon optimizer matching torch.optim.Muon."""

    def __init__(
        self,
        params,
        lr: float = 2e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
    ):
        defaults = dict(
            lr=lr, momentum=momentum, nesterov=nesterov,
            ns_steps=ns_steps, weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            mu = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]
            for p in group["params"]:
                g = p.grad
                if g is None or g.ndim != 2:
                    continue
                state = self.state[p]
                buf = state.get("momentum_buffer")
                if buf is None:
                    buf = torch.zeros_like(g)
                    state["momentum_buffer"] = buf
                buf.mul_(mu).add_(g)
                upd = g.add(buf, alpha=mu) if nesterov else buf
                orth = _zeropower_newtonschulz5(upd, steps=ns_steps)
                rms_scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth, alpha=-lr * rms_scale)
        return loss


class HybridMuonAdam:
    """SuperMimic optimizer wrapper: Muon on hidden 2D Linear weights, Adam on rest."""

    def __init__(
        self,
        modules: List[nn.Module],
        lr: float,
        betas: Tuple[float, float] = (0.9, 0.999),
        use_muon: bool = True,
        device: str = "cuda",
    ):
        use_fused = torch.device(device).type == "cuda"
        hidden: List[nn.Parameter] = []
        if use_muon:
            for module in modules:
                for seq in module.modules():
                    if isinstance(seq, nn.Sequential):
                        linears = [m for m in seq if isinstance(m, nn.Linear)]
                        for lin in linears[1:-1]:
                            if lin.weight.requires_grad and lin.weight.ndim == 2:
                                hidden.append(lin.weight)
        hidden_ids = {id(p) for p in hidden}
        rest = [p for m in modules for p in m.parameters()
                if p.requires_grad and id(p) not in hidden_ids]
        self.optimizers: List[torch.optim.Optimizer] = []
        if rest:
            self.optimizers.append(
                torch.optim.Adam(rest, lr=lr, betas=betas, fused=use_fused)
            )
        if hidden:
            self.optimizers.append(MuonOptimizer(hidden, lr=lr))

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for opt in self.optimizers:
            opt.step()

    def set_lr(self, lr: float) -> None:
        for opt in self.optimizers:
            for g in opt.param_groups:
                g["lr"] = lr

    def state_dict(self) -> dict:
        return {"optimizers": [opt.state_dict() for opt in self.optimizers]}

    def load_state_dict(self, state: dict) -> None:
        for opt, sd in zip(self.optimizers, state["optimizers"]):
            opt.load_state_dict(sd)


# ---------------------------------------------------------------------------
# SuperMimic ReturnSampler (Adaptive Hard-Phase Reset Sampling)
# ---------------------------------------------------------------------------

class PhaseReturnSampler:
    """Port of SuperMimic's ReturnSampler over normalized motion phase bins.

    Tracks discounted return V[b] per phase bin and concentrates resets on
    low-return bins (e.g., backflip takeoff/apex/landing) while preserving
    uniform exploration and memory retention.
    """

    def __init__(
        self,
        num_envs: int,
        bin_count: int = 20,
        horizon: int = 16,
        gamma: float = 0.96,
        memory: int = 256,
        steepness: float = 15.0,
        explore: float = 0.4,
        keep: float = 0.1,
        v_max: float = 5.0,
        device: torch.device = torch.device("cuda"),
    ):
        self.num_envs = int(num_envs)
        self.bin_count = int(bin_count)
        self.horizon = int(horizon)
        self.gamma = float(gamma)
        self.memory = float(memory)
        self.steepness = float(steepness)
        self.explore = float(explore)
        self.keep = float(keep)
        self.v_max = max(float(v_max), 1e-3)
        self.device = device

        self.value = torch.full((self.bin_count,), self.v_max, device=device)
        self.count = torch.zeros(self.bin_count, device=device)
        self.effort = torch.zeros(self.bin_count, dtype=torch.float64, device=device)
        self.probs = torch.full((self.bin_count,), 1.0 / self.bin_count, device=device)

        shape = (self.num_envs, self.horizon)
        self._bins_buf = torch.zeros(shape, dtype=torch.long, device=device)
        self._rewards = torch.zeros(shape, device=device)
        self._terminated = torch.zeros(shape, dtype=torch.bool, device=device)
        self._truncated = torch.zeros(shape, dtype=torch.bool, device=device)
        self._step = 0

    def _phase_to_bin(self, phase: torch.Tensor) -> torch.Tensor:
        return (phase.clamp(0.0, 0.99999) * self.bin_count).long()

    @torch.no_grad()
    def record(
        self,
        phase: torch.Tensor,
        rewards: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        v_max: Optional[float] = None,
    ) -> Optional[torch.Tensor]:
        if v_max is not None and v_max > 1e-3:
            self.v_max = float(v_max)
        col = self._step
        self._bins_buf[:, col] = self._phase_to_bin(phase)
        self._rewards[:, col] = rewards
        self._terminated[:, col] = terminated.bool()
        self._truncated[:, col] = truncated.bool()
        self._step += 1
        if self._step < self.horizon:
            return None
        self._step = 0
        self._update()
        return self.probs

    def _update(self) -> None:
        dones = self._terminated | self._truncated
        next_bins = (self._bins_buf + 1) % self.bin_count
        next_val = torch.where(
            self._terminated,
            torch.zeros_like(self._rewards),
            self.value[next_bins],
        )
        returns = torch.empty_like(self._rewards)
        next_ret = next_val[:, -1]
        for t in range(self.horizon - 1, -1, -1):
            next_ret = torch.where(dones[:, t], next_val[:, t], next_ret)
            returns[:, t] = self._rewards[:, t] + self.gamma * next_ret
            next_ret = returns[:, t]

        flat_bins = self._bins_buf.reshape(-1)
        flat_ret = returns.reshape(-1)
        bin_sum = torch.zeros(self.bin_count, device=self.device)
        bin_cnt = torch.zeros(self.bin_count, device=self.device)
        bin_sum.scatter_add_(0, flat_bins, flat_ret)
        bin_cnt.scatter_add_(0, flat_bins, torch.ones_like(flat_ret))
        # Down-weight per-step correlations roughly by horizon so memory acts per episode
        eff_cnt = bin_cnt / max(float(self.horizon) * 0.5, 1.0)
        eff_sum = bin_sum / max(float(self.horizon) * 0.5, 1.0)
        self.count = self.count.clamp(max=self.memory) + eff_cnt
        self.value = torch.where(
            eff_cnt > 0,
            self.value + (eff_sum - eff_cnt * self.value) / self.count.clamp_min(1e-6),
            self.value,
        )

        # Compute adaptive focus distribution
        v_norm = (self.value / max(self.v_max, 1e-3)).clamp(0.0, 2.0)
        focus = torch.softmax(-self.steepness * v_norm, dim=0)
        self.effort += focus.double().square()
        effort_sum = self.effort.sum()
        keep_dist = (self.effort / effort_sum).float() if effort_sum > 0 else focus
        explore_dist = self.explore / float(self.bin_count)
        probs = explore_dist + (1.0 - self.explore - self.keep) * focus + self.keep * keep_dist
        self.probs = probs / probs.sum().clamp_min(1e-8)

    @torch.no_grad()
    def sample_times(self, motion_lengths: torch.Tensor) -> torch.Tensor:
        n = motion_lengths.shape[0]
        bins = torch.multinomial(self.probs, num_samples=n, replacement=True)
        u = torch.rand(n, device=self.device)
        phase = (bins.float() + u) / float(self.bin_count)
        return phase * motion_lengths


# ---------------------------------------------------------------------------
# Empirical Running Normalization (for Dynamics inputs)
# ---------------------------------------------------------------------------

class RunningNorm(nn.Module):
    """Online mean/std normalizer matching SuperMimic's EmpiricalNormalization."""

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
            m_a = self.var * old_n
            m_b = batch_var * n
            m2 = m_a + m_b + delta.square() * (float(old_n) * float(n) / float(new_n))
            self.var.copy_(m2 / float(new_n))
        self.std.copy_(torch.sqrt(self.var.clamp_min(0.0) + 1e-8).clamp_min(self.eps))
        self.count.fill_(new_n)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = (x - self.mean) / self.std
        return out.clamp(-self.clip, self.clip)


def build_supermimic_mlp(
    input_dim: int,
    hidden_dims: Tuple[int, ...],
    output_dim: int,
) -> nn.Sequential:
    """SuperMimic MLP block: ``(Linear -> LayerNorm -> GELU)* -> Linear``."""
    layers: List[nn.Module] = []
    curr = int(input_dim)
    for h in hidden_dims:
        h = int(h)
        layers.extend([nn.Linear(curr, h), nn.LayerNorm(h), nn.GELU()])
        curr = h
    layers.append(nn.Linear(curr, int(output_dim)))
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------
# Lie-GenCoord State Representation for MimicKit Humanoid
# ---------------------------------------------------------------------------

class LieGenCoordRepresentation(nn.Module):
    """Exact kinematic-manifold state representation for MimicKit characters.

    Full state layout (97-D for 15-body / 28-DoF humanoid):
        root_pos (3) | root_rot (4) | root_vel (3) | root_ang_vel (3)
        | joint_rot ((J-1)*4) | dof_vel (D)

    Dynamics prediction layout (34-D):
        dv_root_local (3) | dw_root_local (3) | d_dof_vel (D)
    """

    def __init__(
        self,
        env,
        decimation: int = 4,
        include_root_xy: bool = False,
        spherical_right_mul: bool = True,
    ):
        super().__init__()
        char = env._kin_char_model
        self._char = char
        self.num_joints = int(char.get_num_joints())
        self.num_nonroot_joints = self.num_joints - 1
        self.dof_size = int(char.get_dof_size())
        self.dt = float(env._engine.get_timestep())
        self.decimation = int(max(1, decimation))
        self.substep_coeff = (self.decimation + 1.0) / (2.0 * self.decimation)
        self.include_root_xy = bool(include_root_xy)
        self.spherical_right_mul = bool(spherical_right_mul)

        # Offsets inside packed full_state
        self.s_root_pos = slice(0, 3)
        self.s_root_rot = slice(3, 7)
        self.s_root_vel = slice(7, 10)
        self.s_root_avel = slice(10, 13)
        jrot_end = 13 + self.num_nonroot_joints * 4
        self.s_joint_rot = slice(13, jrot_end)
        self.s_dof_vel = slice(jrot_end, jrot_end + self.dof_size)
        self.full_state_dim = jrot_end + self.dof_size

        # Representation dim fed to Dynamics MLP (100% gimbal-lock-free on SO(3)):
        # [root_xy(optional 2), root_z(1), root_up_local(3),
        #  local_root_vel(3), local_root_avel(3), joint_rot_6d((J-1)*6), dof_vel(D)]
        self.rep_state_dim = (
            (2 if self.include_root_xy else 0)
            + 1 + 3 + 3 + 3
            + self.num_nonroot_joints * 6
            + self.dof_size
        )
        self.prediction_dim = 6 + self.dof_size

        # Kinematics tree buffers
        parents = [int(char.get_parent_id(j)) for j in range(self.num_joints)]
        self._parents = tuple(parents)
        self.register_buffer("local_translation", char._local_translation.detach().clone())
        self.register_buffer("local_rotation", char._local_rotation.detach().clone())

        # Joint integration metadata (pre-grouped for fast vectorized integration)
        self._joint_types: List[int] = []
        self._joint_dof_starts: List[int] = []
        hinge_j: List[int] = []
        hinge_dof: List[int] = []
        hinge_axes: List[torch.Tensor] = []
        sph_j: List[int] = []
        sph_dofs: List[List[int]] = []
        fixed_j: List[int] = []

        for j in range(1, self.num_joints):
            joint = char.get_joint(j)
            j0 = j - 1
            if joint.joint_type == kin_char_model.JointType.HINGE:
                hinge_j.append(j0)
                hinge_dof.append(int(joint.dof_idx))
                hinge_axes.append(joint.axis.detach().clone().float())
                self._joint_types.append(1)
                self._joint_dof_starts.append(int(joint.dof_idx))
            elif joint.joint_type == kin_char_model.JointType.SPHERICAL:
                sph_j.append(j0)
                d0 = int(joint.dof_idx)
                sph_dofs.append([d0, d0 + 1, d0 + 2])
                self._joint_types.append(2)
                self._joint_dof_starts.append(d0)
            else:
                fixed_j.append(j0)
                self._joint_types.append(0)
                self._joint_dof_starts.append(-1)

        self._hinge_j = hinge_j
        self._sph_j = sph_j
        self._fixed_j = fixed_j
        if hinge_j:
            self.register_buffer("hinge_j_idx", torch.tensor(hinge_j, dtype=torch.long))
            self.register_buffer("hinge_dof_idx", torch.tensor(hinge_dof, dtype=torch.long))
            self.register_buffer("hinge_axes", torch.stack(hinge_axes, dim=0))
        else:
            self.register_buffer("hinge_j_idx", torch.empty(0, dtype=torch.long))
            self.register_buffer("hinge_dof_idx", torch.empty(0, dtype=torch.long))
            self.register_buffer("hinge_axes", torch.empty((0, 3)))

        if sph_j:
            self.register_buffer("sph_j_idx", torch.tensor(sph_j, dtype=torch.long))
            self.register_buffer("sph_dof_idx", torch.tensor(sph_dofs, dtype=torch.long))
        else:
            self.register_buffer("sph_j_idx", torch.empty(0, dtype=torch.long))
            self.register_buffer("sph_dof_idx", torch.empty((0, 3), dtype=torch.long))

        # Precompute scatter permutation from [sph, hinge, fixed] -> [0..J-2]
        ordered = sph_j + hinge_j + fixed_j
        inv_perm = [0] * self.num_nonroot_joints
        for pos, orig_j in enumerate(ordered):
            inv_perm[orig_j] = pos
        self.register_buffer("joint_reassemble_idx", torch.tensor(inv_perm, dtype=torch.long))

        # Key bodies for actor observation
        if env._has_key_bodies():
            self.register_buffer("key_body_ids", env._key_body_ids.detach().clone().long())
        else:
            self.register_buffer("key_body_ids", torch.empty(0, dtype=torch.long))

    @torch.no_grad()
    def pack_from_env(self, env) -> torch.Tensor:
        """Read current simulator state -> (num_envs, full_state_dim)."""
        char_id = env._get_char_id()
        root_pos = env._engine.get_root_pos(char_id)
        root_rot = torch_util.quat_pos(F.normalize(env._engine.get_root_rot(char_id), dim=-1))
        root_vel = env._engine.get_root_vel(char_id)
        root_avel = env._engine.get_root_ang_vel(char_id)
        dof_pos = env._engine.get_dof_pos(char_id)
        dof_vel = env._engine.get_dof_vel(char_id)
        joint_rot = torch_util.quat_pos(F.normalize(env._kin_char_model.dof_to_rot(dof_pos), dim=-1))
        return torch.cat(
            (root_pos, root_rot, root_vel, root_avel,
             joint_rot.reshape(root_pos.shape[0], -1), dof_vel),
            dim=-1,
        )

    def unpack(self, state: torch.Tensor) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        prefix = state.shape[:-1]
        root_pos = state[..., self.s_root_pos]
        root_rot = state[..., self.s_root_rot]
        root_vel = state[..., self.s_root_vel]
        root_avel = state[..., self.s_root_avel]
        joint_rot = state[..., self.s_joint_rot].reshape(*prefix, self.num_nonroot_joints, 4)
        dof_vel = state[..., self.s_dof_vel]
        return root_pos, root_rot, root_vel, root_avel, joint_rot, dof_vel

    def represent(self, state: torch.Tensor) -> torch.Tensor:
        """Map full state -> yaw-invariant, gimbal-free root-frame features.

        Uses projected world up-axis in root frame ``R(q)^T [0, 0, 1]`` (exact
        SuperMimic convention) instead of yaw-Euler ``atan2``, avoiding any
        gimbal singularity when pitching through +/-90 deg during backflips.
        """
        root_pos, root_rot, root_vel, root_avel, joint_rot, dof_vel = self.unpack(state)
        root_inv = torch_util.quat_conjugate(root_rot)

        # World +Z axis expressed in root body frame: third row of R(q)
        x, y, z, w = root_rot.unbind(-1)
        up_local = torch.stack(
            (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
            dim=-1,
        )

        local_vel = torch_util.quat_rotate(root_inv, root_vel)
        local_avel = torch_util.quat_rotate(root_inv, root_avel)
        joint_rot_6d = quat_to_tan_norm_diff(joint_rot).flatten(-2)

        parts: List[torch.Tensor] = []
        if self.include_root_xy:
            parts.append(root_pos[..., :2])
        parts.extend([
            root_pos[..., 2:3],
            up_local,
            local_vel,
            local_avel,
            joint_rot_6d,
            dof_vel,
        ])
        return torch.cat(parts, dim=-1)

    def apply_prediction(
        self,
        state: torch.Tensor,
        pred: torch.Tensor,
        dt: Optional[float] = None,
    ) -> torch.Tensor:
        """Differentiable semi-implicit SO(3) integration: (state, pred) -> next_state."""
        if dt is None:
            dt = self.dt
        c = self.substep_coeff
        root_pos, root_rot, root_vel, root_avel, joint_rot, dof_vel = self.unpack(state)

        pred = pred.clamp(-50.0, 50.0)
        dv_local = pred[..., 0:3]
        dw_local = pred[..., 3:6]
        d_dof_vel = pred[..., 6:]

        dv_world = torch_util.quat_rotate(root_rot, dv_local)
        dw_world = torch_util.quat_rotate(root_rot, dw_local)

        next_root_vel = (root_vel + dv_world).clamp(-30.0, 30.0)
        next_root_avel = (root_avel + dw_world).clamp(-40.0, 40.0)

        v_eff = root_vel + c * (next_root_vel - root_vel)
        w_eff = root_avel + c * (next_root_avel - root_avel)
        next_root_pos = root_pos + v_eff * dt
        next_root_rot = F.normalize(
            torch_util.quat_mul(safe_exp_map_to_quat(w_eff * dt), root_rot), dim=-1
        )

        next_dof_vel = (dof_vel + d_dof_vel).clamp(-50.0, 50.0)
        dq_eff = dof_vel + c * (next_dof_vel - dof_vel)

        parts: List[torch.Tensor] = []
        if len(self._sph_j) > 0:
            sph_q = joint_rot[..., self.sph_j_idx, :]
            sph_w = dq_eff[..., self.sph_dof_idx] * dt
            dq_sph = safe_exp_map_to_quat(sph_w)
            if self.spherical_right_mul:
                next_sph = torch_util.quat_mul(sph_q, dq_sph)
            else:
                next_sph = torch_util.quat_mul(dq_sph, sph_q)
            parts.append(F.normalize(next_sph, dim=-1))

        if len(self._hinge_j) > 0:
            hg_q = joint_rot[..., self.hinge_j_idx, :]
            hg_ang = dq_eff[..., self.hinge_dof_idx] * dt
            axes = self.hinge_axes.expand(*hg_ang.shape, 3)
            dq_hg = safe_axis_angle_to_quat(axes, hg_ang)
            next_hg = torch_util.quat_mul(hg_q, dq_hg)
            parts.append(F.normalize(next_hg, dim=-1))

        if len(self._fixed_j) > 0:
            parts.append(joint_rot[..., self._fixed_j, :])

        stacked = torch.cat(parts, dim=-2)
        next_joint_rot = stacked[..., self.joint_reassemble_idx, :]

        return torch.cat(
            (next_root_pos, next_root_rot, next_root_vel, next_root_avel,
             next_joint_rot.flatten(-2), next_dof_vel),
            dim=-1,
        )

    def forward_kinematics(
        self,
        root_pos: torch.Tensor,
        root_rot: torch.Tensor,
        joint_rot: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Differentiable forward kinematics matching KinCharModel exactly."""
        body_pos: List[torch.Tensor] = [root_pos]
        body_rot: List[torch.Tensor] = [root_rot]
        for j in range(1, self.num_joints):
            parent_idx = self._parents[j]
            parent_pos = body_pos[parent_idx]
            parent_rot = body_rot[parent_idx]
            j_rot = joint_rot[..., j - 1, :]
            local_trans = self.local_translation[j].expand_as(parent_pos)
            local_rot = self.local_rotation[j].expand_as(parent_rot)

            world_trans = torch_util.quat_rotate(parent_rot, local_trans)
            curr_pos = parent_pos + world_trans
            curr_rot = torch_util.quat_mul(parent_rot, torch_util.quat_mul(local_rot, j_rot))
            body_pos.append(curr_pos)
            body_rot.append(curr_rot)

        return torch.stack(body_pos, dim=-2), torch.stack(body_rot, dim=-2)

    def compute_actor_obs(
        self,
        state: torch.Tensor,
        body_pos: torch.Tensor,
        env,
        tar_root_pos: Optional[torch.Tensor] = None,
        tar_root_rot: Optional[torch.Tensor] = None,
        tar_joint_rot: Optional[torch.Tensor] = None,
        tar_key_pos: Optional[torch.Tensor] = None,
        motion_phase: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Differentiable exact replica of DeepMimicEnv._compute_obs."""
        root_pos, root_rot, root_vel, root_avel, joint_rot, dof_vel = self.unpack(state)
        global_obs = bool(env._global_obs)
        root_height_obs = bool(env._root_height_obs)

        if global_obs:
            root_rot_obs = quat_to_tan_norm_diff(root_rot)
            root_vel_obs = root_vel
            root_avel_obs = root_avel
        else:
            heading_inv = calc_heading_quat_inv_diff(root_rot)
            local_root_rot = torch_util.quat_mul(heading_inv, root_rot)
            root_rot_obs = quat_to_tan_norm_diff(local_root_rot)
            root_vel_obs = torch_util.quat_rotate(heading_inv, root_vel)
            root_avel_obs = torch_util.quat_rotate(heading_inv, root_avel)

        joint_rot_obs = quat_to_tan_norm_diff(joint_rot).flatten(-2)
        char_parts: List[torch.Tensor] = []
        if root_height_obs:
            char_parts.append(root_pos[..., 2:3])
        char_parts.extend([root_rot_obs, root_vel_obs, root_avel_obs, joint_rot_obs, dof_vel])

        if self.key_body_ids.numel() > 0:
            key_pos = body_pos[..., self.key_body_ids, :] - root_pos.unsqueeze(-2)
            if not global_obs:
                heading_inv = calc_heading_quat_inv_diff(root_rot).unsqueeze(-2).expand(
                    *key_pos.shape[:-1], 4
                )
                key_pos = torch_util.quat_rotate(heading_inv, key_pos)
            char_parts.append(key_pos.flatten(-2))

        obs_parts: List[torch.Tensor] = [torch.cat(char_parts, dim=-1)]

        if env._enable_phase_obs and motion_phase is not None:
            phase_obs = motion_phase.unsqueeze(-1)
            if env._num_phase_encoding > 0:
                pe_exp = torch.arange(
                    env._num_phase_encoding, device=state.device, dtype=state.dtype
                )
                pe_scale = (2.0 * math.pi * torch.pow(2.0, pe_exp)).unsqueeze(0)
                pe_val = motion_phase.unsqueeze(-1) * pe_scale
                phase_obs = torch.cat((phase_obs, torch.sin(pe_val), torch.cos(pe_val)), dim=-1)
            obs_parts.append(phase_obs)

        if env._enable_tar_obs:
            assert tar_root_pos is not None and tar_root_rot is not None and tar_joint_rot is not None
            # tar_root_pos: (B, K, 3), tar_root_rot: (B, K, 4), tar_joint_rot: (B, K, J-1, 4)
            if global_obs:
                ref_pos = root_pos.unsqueeze(-2)
                rpos_delta = tar_root_pos - ref_pos
                if root_height_obs:
                    tar_rpos_obs = torch.cat((rpos_delta[..., :2], tar_root_pos[..., 2:3]), dim=-1)
                else:
                    tar_rpos_obs = rpos_delta[..., :2]
                tar_rrot_obs = quat_to_tan_norm_diff(tar_root_rot)
                tar_jrot_obs = quat_to_tan_norm_diff(tar_joint_rot).flatten(-2)
                tar_step_parts = [tar_rpos_obs, tar_rrot_obs, tar_jrot_obs]
                if self.key_body_ids.numel() > 0 and tar_key_pos is not None:
                    tar_kpos_rel = tar_key_pos - tar_root_pos.unsqueeze(-2)
                    tar_step_parts.append(tar_kpos_rel.flatten(-2))
                tar_obs = torch.cat(tar_step_parts, dim=-1).flatten(-2)
            else:
                ref_pos = tar_root_pos[..., 0:1, :]
                ref_rot = tar_root_rot[..., 0, :]
                h_inv = calc_heading_quat_inv_diff(ref_rot).unsqueeze(-2)
                rpos_delta = torch_util.quat_rotate(
                    h_inv.expand(*tar_root_pos.shape[:-1], 4), tar_root_pos - ref_pos
                )
                if root_height_obs:
                    tar_rpos_obs = torch.cat((rpos_delta[..., :2], tar_root_pos[..., 2:3]), dim=-1)
                else:
                    tar_rpos_obs = rpos_delta[..., :2]
                tar_rrot_obs = quat_to_tan_norm_diff(
                    torch_util.quat_mul(h_inv.expand_as(tar_root_rot), tar_root_rot)
                )
                tar_jrot_obs = quat_to_tan_norm_diff(tar_joint_rot).flatten(-2)
                tar_step_parts = [tar_rpos_obs, tar_rrot_obs, tar_jrot_obs]
                if self.key_body_ids.numel() > 0 and tar_key_pos is not None:
                    tar_kpos_rel = tar_key_pos - tar_root_pos.unsqueeze(-2)
                    h_inv_k = h_inv.unsqueeze(-2).expand(*tar_kpos_rel.shape[:-1], 4)
                    tar_kpos_rel = torch_util.quat_rotate(h_inv_k, tar_kpos_rel)
                    tar_step_parts.append(tar_kpos_rel.flatten(-2))
                tar_obs = torch.cat(tar_step_parts, dim=-1).flatten(-2)
            obs_parts.append(tar_obs)

        return torch.cat(obs_parts, dim=-1)

    def compute_mira_error_metrics(
        self,
        state: torch.Tensor,
        body_pos: torch.Tensor,
        body_rot: torch.Tensor,
        ref_root_pos: torch.Tensor,
        ref_root_vel: torch.Tensor,
        ref_root_avel: torch.Tensor,
        ref_dof_vel: torch.Tensor,
        ref_body_pos: torch.Tensor,
        ref_body_rot: torch.Tensor,
    ) -> torch.Tensor:
        """Differentiable 64-D non-negative MIRA physical error vector.

        Matches ``ADDPairErrorMetrics`` channel-for-channel while replacing
        singular zero-error norms / arccos with smooth NaN-free derivatives.
        """
        root_pos, _, root_vel, root_avel, _, dof_vel = self.unpack(state)
        root_pos_err = safe_norm(ref_root_pos - root_pos, dim=-1, keepdim=True)
        angles = safe_quat_geodesic_angle(body_rot, ref_body_rot)
        root_rot_err = angles[..., :1]
        body_rot_err = angles[..., 1:]

        rel_body_pos = body_pos - root_pos.unsqueeze(-2)
        ref_rel_body_pos = ref_body_pos - ref_root_pos.unsqueeze(-2)
        body_pos_err = safe_norm(ref_rel_body_pos[..., 1:, :] - rel_body_pos[..., 1:, :], dim=-1)

        dof_vel_err = safe_abs(ref_dof_vel - dof_vel)
        root_vel_err = safe_abs(ref_root_vel - root_vel)
        root_avel_err = safe_abs(ref_root_avel - root_avel)

        return torch.cat(
            (root_pos_err, root_rot_err, body_pos_err, body_rot_err,
             dof_vel_err, root_vel_err, root_avel_err),
            dim=-1,
        )

    def compute_add_disc_obs(
        self,
        state: torch.Tensor,
        body_pos: torch.Tensor,
        global_obs: bool = True,
    ) -> torch.Tensor:
        """Differentiable 172-D ADD disc_obs WITHOUT root_pos.detach()."""
        root_pos, root_rot, root_vel, root_avel, joint_rot, dof_vel = self.unpack(state)
        rel_body_pos = body_pos - root_pos.unsqueeze(-2)

        if global_obs:
            root_pos_obs = root_pos
            root_rot_obs = quat_to_tan_norm_diff(root_rot)
            root_vel_obs = root_vel
            root_avel_obs = root_avel
            body_pos_obs = rel_body_pos
        else:
            root_pos_obs = torch.cat((torch.zeros_like(root_pos[..., :2]), root_pos[..., 2:3]), dim=-1)
            h_inv = calc_heading_quat_inv_diff(root_rot)
            root_rot_obs = quat_to_tan_norm_diff(torch_util.quat_mul(h_inv, root_rot))
            body_pos_obs = torch_util.quat_rotate(
                h_inv.unsqueeze(-2).expand(*rel_body_pos.shape[:-1], 4), rel_body_pos
            )
            root_vel_obs = torch_util.quat_rotate(h_inv, root_vel)
            root_avel_obs = torch_util.quat_rotate(h_inv, root_avel)

        joint_rot_obs = quat_to_tan_norm_diff(joint_rot).flatten(-2)
        return torch.cat(
            (root_pos_obs, root_rot_obs, joint_rot_obs, body_pos_obs.flatten(-2),
             root_vel_obs, root_avel_obs, dof_vel),
            dim=-1,
        )

    def bryson_loss_blocks(self, state: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Channel blocks for SuperMimic's Bryson's-rule supervised WM loss."""
        root_pos, root_rot, root_vel, root_avel, joint_rot, dof_vel = self.unpack(state)
        return {
            "root_pos": root_pos,
            "root_ori": quat_to_tan_norm_diff(root_rot),
            "joint_ori": quat_to_tan_norm_diff(joint_rot).flatten(-2),
            "root_vel": root_vel,
            "root_avel": root_avel,
            "dof_vel": dof_vel,
        }


# ---------------------------------------------------------------------------
# Differentiable Dynamics Network
# ---------------------------------------------------------------------------

class DynamicsModel(nn.Module):
    """SuperMimic differentiable world model: (state, action) -> next_state."""

    def __init__(
        self,
        representation: LieGenCoordRepresentation,
        action_dim: int,
        hidden_dims: Tuple[int, ...] = (1024, 1024, 1024),
    ):
        super().__init__()
        self.representation = representation
        self.action_dim = int(action_dim)
        self.state_norm = RunningNorm(representation.rep_state_dim)
        self.action_norm = RunningNorm(self.action_dim)
        self.mlp = build_supermimic_mlp(
            representation.rep_state_dim + self.action_dim,
            hidden_dims,
            representation.prediction_dim,
        )
        # Small final layer init so initial rollout stays close to ballistic integration
        nn.init.uniform_(self.mlp[-1].weight, -1e-3, 1e-3)
        nn.init.zeros_(self.mlp[-1].bias)

    @torch.no_grad()
    def update_normalization(self, states: torch.Tensor, actions: torch.Tensor) -> None:
        rep_states = self.representation.represent(states)
        self.state_norm.update(rep_states)
        self.action_norm.update(actions)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        rep_state = self.representation.represent(state)
        x = torch.cat((self.state_norm(rep_state), self.action_norm(action)), dim=-1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            pred = self.mlp(x).float()
        return self.representation.apply_prediction(state, pred)


# ---------------------------------------------------------------------------
# Fast Per-Env Circular Trajectory Buffer
# ---------------------------------------------------------------------------

class CircularTrajectoryBuffer:
    """Per-env circular GPU buffer supporting done-free sequence sampling."""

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

    @torch.no_grad()
    def add(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
        done: torch.Tensor,
        motion_id: torch.Tensor,
        motion_time: torch.Tensor,
    ) -> None:
        idx = self.ptr
        self.states[:, idx].copy_(state)
        self.actions[:, idx].copy_(action)
        self.prev_actions[:, idx].copy_(prev_action)
        self.dones[:, idx].copy_(done.bool())
        self.motion_ids[:, idx].copy_(motion_id)
        self.motion_times[:, idx].copy_(motion_time)
        self.ptr = (idx + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1

    def _valid_sequence_mask(self, seq_len: int) -> torch.Tensor:
        """Return (E, T) bool mask of valid window starts [t .. t + seq_len - 1]."""
        T = self.size
        if T < seq_len:
            return torch.zeros((self.num_envs, max(T, 1)), device=self.device, dtype=torch.bool)

        # Unroll chronologically if ring wrapped
        if self.size < self.capacity:
            dones = self.dones[:, :T]
            # A window starting at t uses transitions t -> t+1 -> ... -> t+seq_len-1.
            # None of steps t .. t + seq_len - 2 may have done=True (which resets before t+1).
            valid = torch.ones((self.num_envs, T - seq_len + 1), device=self.device, dtype=torch.bool)
            for k in range(seq_len - 1):
                valid &= ~dones[:, k : T - seq_len + 1 + k]
            return valid

        # Wrapped ring: avoid crossing self.ptr boundary and avoid internal dones
        dones = self.dones
        valid = torch.ones((self.num_envs, self.capacity), device=self.device, dtype=torch.bool)
        t_idx = torch.arange(self.capacity, device=self.device)
        for k in range(seq_len - 1):
            step_idx = (t_idx + k) % self.capacity
            valid &= ~dones[:, step_idx]
            # Next step (step_idx + 1) cannot wrap over ptr (newest -> oldest seam)
            seam = ((step_idx + 1) % self.capacity) == self.ptr
            valid[:, seam] = False
        return valid

    @torch.no_grad()
    def sample_sequences(
        self, seq_len: int, batch_size: int
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Sample done-free ``(states, actions)`` windows of shape ``(B, seq_len, D)``."""
        valid = self._valid_sequence_mask(seq_len)
        valid_flat = valid.reshape(-1)
        valid_indices = valid_flat.nonzero(as_tuple=False).squeeze(-1)
        if valid_indices.numel() == 0:
            return None
        choice = valid_indices[torch.randint(valid_indices.numel(), (batch_size,), device=self.device)]
        width = valid.shape[1]
        env_idx = choice // width
        start_t = choice % width
        offsets = torch.arange(seq_len, device=self.device).unsqueeze(0)
        time_idx = (start_t.unsqueeze(1) + offsets) % self.capacity
        env_grid = env_idx.unsqueeze(1).expand(-1, seq_len)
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
            "motion_time": self.motion_times[env_idx, t_idx],
        }


# ---------------------------------------------------------------------------
# SuperMimic Differentiable Tracking Reward, Soft Termination & GAE
# ---------------------------------------------------------------------------

def compute_gaussian_tracking_reward(
    rep: LieGenCoordRepresentation,
    state: torch.Tensor,
    body_pos: torch.Tensor,
    body_rot: torch.Tensor,
    action: torch.Tensor,
    prev_action: torch.Tensor,
    ref_root_pos: torch.Tensor,
    ref_root_rot: torch.Tensor,
    ref_root_vel: torch.Tensor,
    ref_root_avel: torch.Tensor,
    ref_dof_vel: torch.Tensor,
    ref_body_pos: torch.Tensor,
    ref_body_rot: torch.Tensor,
    dt: float,
    action_rate_weight: float = 0.05,
) -> torch.Tensor:
    """SuperMimic Gaussian-kernel differentiable tracking reward."""
    root_pos, root_rot, root_vel, root_avel, _, dof_vel = rep.unpack(state)

    # Root global position and orientation
    root_pos_sq = torch.sum((root_pos - ref_root_pos).square(), dim=-1)
    root_rot_sq = safe_quat_geodesic_angle(root_rot, ref_root_rot).square()

    # Root-relative body positions and world body orientations
    rel_body_pos = body_pos - root_pos.unsqueeze(-2)
    ref_rel_body_pos = ref_body_pos - ref_root_pos.unsqueeze(-2)
    body_pos_sq = torch.sum((rel_body_pos - ref_rel_body_pos).square(), dim=-1).mean(dim=-1)
    body_rot_sq = safe_quat_geodesic_angle(body_rot, ref_body_rot).square().mean(dim=-1)

    # Velocities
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
    action_rate = torch.sum((action - prev_action).square(), dim=-1)
    return dt * (r - action_rate_weight * action_rate)


def compute_soft_termination(
    root_pos: torch.Tensor,
    root_rot: torch.Tensor,
    body_pos: torch.Tensor,
    ref_root_pos: torch.Tensor,
    ref_root_rot: torch.Tensor,
    ref_body_pos: torch.Tensor,
    pose_termination_dist: float = 1.0,
    termination_softness: float = 0.05,
    non_contact_body_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """SuperMimic smooth sigmoid termination probability matching MimicKit rules."""
    body_err = safe_norm(body_pos - ref_body_pos, dim=-1).max(dim=-1).values
    height_err = safe_abs(root_pos[..., 2] - ref_root_pos[..., 2])
    # Up-vector z component in world frame: 1 - 2(x^2 + y^2) for xyzw quat
    up_z = 1.0 - 2.0 * (root_rot[..., 0].square() + root_rot[..., 1].square())
    ref_up_z = 1.0 - 2.0 * (ref_root_rot[..., 0].square() + ref_root_rot[..., 1].square())
    tilt_err = safe_abs(up_z - ref_up_z)

    norm_err = torch.maximum(
        body_err / max(pose_termination_dist, 1e-3),
        torch.maximum(height_err / 0.5, tilt_err / 0.8),
    )
    if non_contact_body_ids is not None and non_contact_body_ids.numel() > 0:
        # Penalize non-contact bodies (e.g., torso/knees/hands) touching the floor
        # when the reference keeps them clearly airborne (> 0.22 m).
        nc_z = body_pos[..., non_contact_body_ids, 2]
        ref_nc_z = ref_body_pos[..., non_contact_body_ids, 2]
        contact_pen = ((0.16 - nc_z) / 0.08).clamp(min=0.0)
        contact_pen = torch.where(ref_nc_z > 0.22, contact_pen, torch.zeros_like(contact_pen))
        norm_err = torch.maximum(norm_err, contact_pen.max(dim=-1).values)

    return torch.sigmoid((norm_err - 1.0) / max(termination_softness, 1e-4))


def compute_gae_returns(
    values: torch.Tensor,
    last_value: torch.Tensor,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    lam: float,
) -> torch.Tensor:
    """SuperMimic soft-done GAE returns ``(H, B)``."""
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


# ---------------------------------------------------------------------------
# Vectorized Reference Trajectory Prefetch for Imagined Rollouts
# ---------------------------------------------------------------------------

@torch.no_grad()
def prefetch_reference_horizon(
    env,
    rep: LieGenCoordRepresentation,
    motion_ids: torch.Tensor,
    motion_times0: torch.Tensor,
    horizon: int,
) -> Dict[str, torch.Tensor]:
    """Fetch all reference frames and tar_obs frames for steps 0..horizon at once."""
    B = motion_ids.shape[0]
    dt = rep.dt
    mlib = env._motion_lib

    # Post-step reference frames for steps 1..horizon -> (H, B, ...)
    step_offsets = torch.arange(1, horizon + 1, device=motion_ids.device, dtype=torch.float32) * dt
    mt_steps = motion_times0.unsqueeze(0) + step_offsets.unsqueeze(1)  # (H, B)
    mid_steps = motion_ids.unsqueeze(0).expand(horizon, B)

    flat_ids = mid_steps.reshape(-1)
    flat_times = mt_steps.reshape(-1)
    r_pos, r_rot, r_vel, r_avel, j_rot, d_vel = mlib.calc_motion_frame(flat_ids, flat_times)
    b_pos, b_rot = rep.forward_kinematics(r_pos, r_rot, j_rot)

    # Non-looping clip termination mask (for soft-done clamping at clip end)
    motion_lens = mlib.get_motion_length(flat_ids)
    loop_modes = mlib.get_motion_loop_mode(flat_ids)
    is_nonloop = loop_modes != motion.LoopMode.WRAP.value
    clip_end = (flat_times >= motion_lens) & is_nonloop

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
    }

    # Observation target frames for t = 0..horizon (inclusive for critic bootstrap)
    obs_offsets = torch.arange(0, horizon + 1, device=motion_ids.device, dtype=torch.float32) * dt
    obs_mt = motion_times0.unsqueeze(0) + obs_offsets.unsqueeze(1)  # (H+1, B)
    obs_mid = motion_ids.unsqueeze(0).expand(horizon + 1, B)

    if env._enable_phase_obs:
        out["obs_phase"] = mlib.calc_motion_phase(
            obs_mid.reshape(-1), obs_mt.reshape(-1)
        ).reshape(horizon + 1, B)

    if env._enable_tar_obs:
        K = int(env._tar_obs_steps.shape[0])
        tar_dt = env._tar_obs_steps.float() * dt  # (K,)
        tar_times = obs_mt.unsqueeze(-1) + tar_dt.view(1, 1, K)  # (H+1, B, K)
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

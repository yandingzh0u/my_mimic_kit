"""Differentiable SO(3) Lie-GenCoord kinematics, observations, and MIRA error bridge."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

import anim.kin_char_model as kin_char_model
from learning.mira.scene_objects import (
    SceneObjectAdapter,
    build_scene_object_adapter,
    env_has_scene_geometry,
)
import util.torch_util as torch_util


# ---------------------------------------------------------------------------
# Smooth, NaN-free differentiable primitives (MimicKit xyzw quaternions)
# ---------------------------------------------------------------------------

def safe_norm(
    x: torch.Tensor,
    dim: int = -1,
    keepdim: bool = False,
    eps: float = 1e-8,
) -> torch.Tensor:
    return torch.sqrt(torch.sum(x * x, dim=dim, keepdim=keepdim) + eps)


def safe_abs(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return torch.sqrt(x * x + eps)


def safe_exp_map_to_quat(rot_vec: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Smooth SO(3) exponential map -> unit xyzw quaternion with finite grad at 0."""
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


def safe_quat_geodesic_angle(
    q1: torch.Tensor,
    q2: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Smooth geodesic rotation angle in [0, pi] between xyzw quaternions."""
    dq = torch_util.quat_mul(torch_util.quat_conjugate(q1), q2)
    v_norm = torch.sqrt(torch.sum(dq[..., :3] * dq[..., :3], dim=-1) + eps)
    w_abs = torch.sqrt(dq[..., 3] * dq[..., 3] + eps)
    return 2.0 * torch.atan2(v_norm, w_abs)


def quat_to_tan_norm_diff(q: torch.Tensor) -> torch.Tensor:
    """Differentiable 6D (tan, norm) rotation from xyzw quaternion."""
    x, y, z, w = q.unbind(-1)
    tx = 1.0 - 2.0 * (y * y + z * z)
    ty = 2.0 * (x * y + z * w)
    tz = 2.0 * (x * z - y * w)
    nx = 2.0 * (x * z + y * w)
    ny = 2.0 * (y * z - x * w)
    nz = 1.0 - 2.0 * (x * x + y * y)
    return torch.stack((tx, ty, tz, nx, ny, nz), dim=-1)


def calc_heading_quat_inv_diff(q: torch.Tensor) -> torch.Tensor:
    """Smooth, gimbal-safe inverse yaw quaternion around +Z from xyzw quaternion."""
    x, y, z, w = q.unbind(-1)
    fx = 1.0 - 2.0 * (y * y + z * z)
    fy = 2.0 * (x * y + z * w)
    degenerate = (fx * fx + fy * fy) < 1e-10
    fx_safe = torch.where(degenerate, torch.ones_like(fx), fx)
    fy_safe = torch.where(degenerate, torch.zeros_like(fy), fy)
    half = -0.5 * torch.atan2(fy_safe, fx_safe)
    zeros = torch.zeros_like(half)
    return torch.stack((zeros, zeros, torch.sin(half), torch.cos(half)), dim=-1)


# ---------------------------------------------------------------------------
# Lie-GenCoord Kinematic State Representation (+ Optional Dynamic Scene Object)
# ---------------------------------------------------------------------------

class LieGenCoordRepresentation(nn.Module):
    """Gimbal-free Lie-group representation for humanoid + coupled rigid-body objects.

    Humanoid state layout (97-D for 15-body / 28-DoF humanoid):
        root_pos (3) | root_rot (4) | root_vel (3) | root_ang_vel (3)
        | joint_rot ((J-1)*4) | dof_vel (D)
    Followed by ``scene_object.state_dim`` dims for coupled rigid objects
    (0 for flat/static scenes, 6 for Soccer ball, 13 for Box Carry).

    Dynamics increment layout (``34 + scene_object.pred_dim``):
        dv_root_local (3) | dw_root_local (3) | d_dof_vel (D) | d_obj_vel (...)
    """

    def __init__(
        self,
        env,
        decimation: Optional[int] = None,
        include_root_xy: Union[bool, str] = "auto",
        spherical_right_mul: bool = True,
        default_dt: float = 1.0 / 30.0,
        scene_object: Optional[SceneObjectAdapter] = None,
    ):
        super().__init__()
        char = env._kin_char_model
        self._char = char
        self.num_joints = int(char.get_num_joints())
        self.num_nonroot_joints = self.num_joints - 1
        self.dof_size = int(char.get_dof_size())
        engine = getattr(env, "_engine", None)
        self.dt = float(engine.get_timestep()) if engine is not None else float(default_dt)
        if decimation is None:
            decimation = int(getattr(engine, "_sim_steps", 4))
        self.decimation = int(max(1, decimation))
        self.substep_coeff = (self.decimation + 1.0) / (2.0 * self.decimation)

        if isinstance(include_root_xy, str):
            if include_root_xy.lower() != "auto":
                raise ValueError(f"include_root_xy must be bool or 'auto', got {include_root_xy!r}")
            self.include_root_xy = env_has_scene_geometry(env)
        else:
            self.include_root_xy = bool(include_root_xy)
        self.spherical_right_mul = bool(spherical_right_mul)

        # Coupled dynamic scene-object adapter (zero overhead for pure humanoid envs)
        self.scene_object: SceneObjectAdapter = (
            scene_object if scene_object is not None else build_scene_object_adapter(env)
        )

        # Packed state slices
        self.s_root_pos = slice(0, 3)
        self.s_root_rot = slice(3, 7)
        self.s_root_vel = slice(7, 10)
        self.s_root_avel = slice(10, 13)
        jrot_end = 13 + self.num_nonroot_joints * 4
        self.s_joint_rot = slice(13, jrot_end)
        human_end = jrot_end + self.dof_size
        self.s_dof_vel = slice(jrot_end, human_end)
        self.human_state_dim = human_end
        self.s_obj_state = slice(human_end, human_end + self.scene_object.state_dim)
        self.full_state_dim = human_end + self.scene_object.state_dim

        # Gimbal-free dynamics feature dim:
        # [root_xy(optional 2), root_z(1), up_local(3), local_vel(3),
        #  local_avel(3), joint_rot_6d((J-1)*6), dof_vel(D), obj_rep(...)]
        self.rep_state_dim = (
            (2 if self.include_root_xy else 0)
            + 1 + 3 + 3 + 3
            + self.num_nonroot_joints * 6
            + self.dof_size
            + self.scene_object.rep_dim
        )
        self.human_pred_dim = 6 + self.dof_size
        self.prediction_dim = self.human_pred_dim + self.scene_object.pred_dim

        # Kinematic tree buffers
        self._parents = tuple(int(char.get_parent_id(j)) for j in range(self.num_joints))
        self.register_buffer("local_translation", char._local_translation.detach().clone())
        self.register_buffer("local_rotation", char._local_rotation.detach().clone())

        # Joint integration metadata grouped by type for vectorized SO(3) updates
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
            elif joint.joint_type == kin_char_model.JointType.SPHERICAL:
                sph_j.append(j0)
                d0 = int(joint.dof_idx)
                sph_dofs.append([d0, d0 + 1, d0 + 2])
            else:
                fixed_j.append(j0)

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

        ordered = sph_j + hinge_j + fixed_j
        inv_perm = [0] * self.num_nonroot_joints
        for pos, orig_j in enumerate(ordered):
            inv_perm[orig_j] = pos
        self.register_buffer("joint_reassemble_idx", torch.tensor(inv_perm, dtype=torch.long))

        has_key_bodies = getattr(env, "_has_key_bodies", None)
        if callable(has_key_bodies) and has_key_bodies():
            self.register_buffer("key_body_ids", env._key_body_ids.detach().clone().long())
        else:
            self.register_buffer("key_body_ids", torch.empty(0, dtype=torch.long))

    @torch.no_grad()
    def pack_from_env(self, env) -> torch.Tensor:
        """Read current simulator state -> ``(num_envs, full_state_dim)``."""
        char_id = env._get_char_id()
        root_pos = env._engine.get_root_pos(char_id)
        root_rot = torch_util.quat_pos(F.normalize(env._engine.get_root_rot(char_id), dim=-1))
        root_vel = env._engine.get_root_vel(char_id)
        root_avel = env._engine.get_root_ang_vel(char_id)
        dof_pos = env._engine.get_dof_pos(char_id)
        dof_vel = env._engine.get_dof_vel(char_id)
        joint_rot = torch_util.quat_pos(
            F.normalize(env._kin_char_model.dof_to_rot(dof_pos), dim=-1)
        )
        parts = [
            root_pos, root_rot, root_vel, root_avel,
            joint_rot.reshape(root_pos.shape[0], -1), dof_vel,
        ]
        obj_state = self.scene_object.pack_from_env(env)
        if obj_state is not None:
            parts.append(obj_state)
        return torch.cat(parts, dim=-1)

    def unpack(
        self, state: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        prefix = state.shape[:-1]
        return (
            state[..., self.s_root_pos],
            state[..., self.s_root_rot],
            state[..., self.s_root_vel],
            state[..., self.s_root_avel],
            state[..., self.s_joint_rot].reshape(*prefix, self.num_nonroot_joints, 4),
            state[..., self.s_dof_vel],
        )

    def unpack_object(self, state: torch.Tensor) -> Optional[torch.Tensor]:
        if self.scene_object.state_dim == 0:
            return None
        return state[..., self.s_obj_state]

    def map_action(
        self,
        action: torch.Tensor,
        motion_ids: torch.Tensor,
        motion_time: torch.Tensor,
        env,
    ) -> torch.Tensor:
        """Differentiably map actor output to physical PD target sent to PhysX."""
        return self.scene_object.map_action(action, motion_ids, motion_time, env)

    def represent(self, state: torch.Tensor) -> torch.Tensor:
        """Map full state -> gimbal-free root-frame features (humanoid + scene object)."""
        root_pos, root_rot, root_vel, root_avel, joint_rot, dof_vel = self.unpack(state)
        root_inv = torch_util.quat_conjugate(root_rot)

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
        parts.extend([root_pos[..., 2:3], up_local, local_vel, local_avel, joint_rot_6d, dof_vel])

        obj_state = self.unpack_object(state)
        if obj_state is not None:
            obj_rep = self.scene_object.represent(obj_state, root_pos, root_rot)
            if obj_rep is not None:
                parts.append(obj_rep)
        return torch.cat(parts, dim=-1)

    def apply_prediction(
        self,
        state: torch.Tensor,
        pred: torch.Tensor,
        dt: Optional[float] = None,
    ) -> torch.Tensor:
        """Differentiable semi-implicit SO(3) integration: ``(state, pred) -> next_state``."""
        if dt is None:
            dt = self.dt
        c = self.substep_coeff
        root_pos, root_rot, root_vel, root_avel, joint_rot, dof_vel = self.unpack(state)

        human_pred = pred[..., : self.human_pred_dim].clamp(-50.0, 50.0)
        dv_world = torch_util.quat_rotate(root_rot, human_pred[..., 0:3])
        dw_world = torch_util.quat_rotate(root_rot, human_pred[..., 3:6])

        next_root_vel = (root_vel + dv_world).clamp(-30.0, 30.0)
        next_root_avel = (root_avel + dw_world).clamp(-40.0, 40.0)

        v_eff = root_vel + c * (next_root_vel - root_vel)
        w_eff = root_avel + c * (next_root_avel - root_avel)
        next_root_pos = root_pos + v_eff * dt
        next_root_rot = F.normalize(
            torch_util.quat_mul(safe_exp_map_to_quat(w_eff * dt), root_rot), dim=-1
        )

        next_dof_vel = (dof_vel + human_pred[..., 6:]).clamp(-50.0, 50.0)
        dq_eff = dof_vel + c * (next_dof_vel - dof_vel)

        parts: List[torch.Tensor] = []
        if self._sph_j:
            sph_q = joint_rot[..., self.sph_j_idx, :]
            dq_sph = safe_exp_map_to_quat(dq_eff[..., self.sph_dof_idx] * dt)
            next_sph = (
                torch_util.quat_mul(sph_q, dq_sph)
                if self.spherical_right_mul
                else torch_util.quat_mul(dq_sph, sph_q)
            )
            parts.append(F.normalize(next_sph, dim=-1))

        if self._hinge_j:
            hg_q = joint_rot[..., self.hinge_j_idx, :]
            hg_ang = dq_eff[..., self.hinge_dof_idx] * dt
            dq_hg = safe_axis_angle_to_quat(self.hinge_axes.expand(*hg_ang.shape, 3), hg_ang)
            parts.append(F.normalize(torch_util.quat_mul(hg_q, dq_hg), dim=-1))

        if self._fixed_j:
            parts.append(joint_rot[..., self._fixed_j, :])

        next_joint_rot = torch.cat(parts, dim=-2)[..., self.joint_reassemble_idx, :]
        out_parts = [
            next_root_pos, next_root_rot, next_root_vel, next_root_avel,
            next_joint_rot.flatten(-2), next_dof_vel,
        ]
        obj_state = self.unpack_object(state)
        if obj_state is not None:
            obj_pred = pred[..., self.human_pred_dim :]
            next_obj = self.scene_object.apply_prediction(obj_state, obj_pred, root_rot, dt, c)
            if next_obj is not None:
                out_parts.append(next_obj)
        return torch.cat(out_parts, dim=-1)

    def forward_kinematics(
        self,
        root_pos: torch.Tensor,
        root_rot: torch.Tensor,
        joint_rot: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Differentiable forward kinematics matching ``KinCharModel``."""
        body_pos: List[torch.Tensor] = [root_pos]
        body_rot: List[torch.Tensor] = [root_rot]
        for j in range(1, self.num_joints):
            parent_idx = self._parents[j]
            parent_pos = body_pos[parent_idx]
            parent_rot = body_rot[parent_idx]
            j_rot = joint_rot[..., j - 1, :]
            local_trans = self.local_translation[j].expand_as(parent_pos)
            local_rot = self.local_rotation[j].expand_as(parent_rot)

            curr_pos = parent_pos + torch_util.quat_rotate(parent_rot, local_trans)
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
        motion_time: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Differentiable replica of ``DeepMimicEnv`` (+ scene-object) observations."""
        root_pos, root_rot, root_vel, root_avel, joint_rot, dof_vel = self.unpack(state)
        global_obs = bool(env._global_obs)
        root_height_obs = bool(env._root_height_obs)

        if global_obs:
            root_rot_obs = quat_to_tan_norm_diff(root_rot)
            root_vel_obs = root_vel
            root_avel_obs = root_avel
        else:
            heading_inv = calc_heading_quat_inv_diff(root_rot)
            root_rot_obs = quat_to_tan_norm_diff(torch_util.quat_mul(heading_inv, root_rot))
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
                h_inv = calc_heading_quat_inv_diff(root_rot).unsqueeze(-2).expand(
                    *key_pos.shape[:-1], 4
                )
                key_pos = torch_util.quat_rotate(h_inv, key_pos)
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
            if global_obs:
                rpos_delta = tar_root_pos - root_pos.unsqueeze(-2)
                tar_rpos_obs = (
                    torch.cat((rpos_delta[..., :2], tar_root_pos[..., 2:3]), dim=-1)
                    if root_height_obs else rpos_delta[..., :2]
                )
                tar_rrot_obs = quat_to_tan_norm_diff(tar_root_rot)
                tar_jrot_obs = quat_to_tan_norm_diff(tar_joint_rot).flatten(-2)
                tar_step_parts = [tar_rpos_obs, tar_rrot_obs, tar_jrot_obs]
                if self.key_body_ids.numel() > 0 and tar_key_pos is not None:
                    tar_step_parts.append((tar_key_pos - tar_root_pos.unsqueeze(-2)).flatten(-2))
                tar_obs = torch.cat(tar_step_parts, dim=-1).flatten(-2)
            else:
                ref_pos = tar_root_pos[..., 0:1, :]
                h_inv = calc_heading_quat_inv_diff(tar_root_rot[..., 0, :]).unsqueeze(-2)
                rpos_delta = torch_util.quat_rotate(
                    h_inv.expand(*tar_root_pos.shape[:-1], 4), tar_root_pos - ref_pos
                )
                tar_rpos_obs = (
                    torch.cat((rpos_delta[..., :2], tar_root_pos[..., 2:3]), dim=-1)
                    if root_height_obs else rpos_delta[..., :2]
                )
                tar_rrot_obs = quat_to_tan_norm_diff(
                    torch_util.quat_mul(h_inv.expand_as(tar_root_rot), tar_root_rot)
                )
                tar_jrot_obs = quat_to_tan_norm_diff(tar_joint_rot).flatten(-2)
                tar_step_parts = [tar_rpos_obs, tar_rrot_obs, tar_jrot_obs]
                if self.key_body_ids.numel() > 0 and tar_key_pos is not None:
                    tar_kpos_rel = tar_key_pos - tar_root_pos.unsqueeze(-2)
                    h_inv_k = h_inv.unsqueeze(-2).expand(*tar_kpos_rel.shape[:-1], 4)
                    tar_step_parts.append(torch_util.quat_rotate(h_inv_k, tar_kpos_rel).flatten(-2))
                tar_obs = torch.cat(tar_step_parts, dim=-1).flatten(-2)
            obs_parts.append(tar_obs)

        obj_state = self.unpack_object(state)
        if obj_state is not None:
            obj_tail = self.scene_object.compute_actor_obs_tail(
                obj_state=obj_state,
                root_pos=root_pos,
                root_rot=root_rot,
                body_pos=body_pos,
                motion_time=motion_time,
                env=env,
            )
            if obj_tail is not None:
                obs_parts.append(obj_tail)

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
        motion_time: Optional[torch.Tensor] = None,
        env=None,
    ) -> torch.Tensor:
        """Differentiable non-negative MIRA physical error vector (humanoid + scene object)."""
        root_pos, _, root_vel, root_avel, _, dof_vel = self.unpack(state)
        root_pos_err = safe_norm(ref_root_pos - root_pos, dim=-1, keepdim=True)
        angles = safe_quat_geodesic_angle(body_rot, ref_body_rot)
        rel_body_pos = body_pos - root_pos.unsqueeze(-2)
        ref_rel_body_pos = ref_body_pos - ref_root_pos.unsqueeze(-2)
        body_pos_err = safe_norm(
            ref_rel_body_pos[..., 1:, :] - rel_body_pos[..., 1:, :], dim=-1
        )
        human = torch.cat((
            root_pos_err,
            angles[..., :1],
            body_pos_err,
            angles[..., 1:],
            safe_abs(ref_dof_vel - dof_vel),
            safe_abs(ref_root_vel - root_vel),
            safe_abs(ref_root_avel - root_avel),
        ), dim=-1)

        obj_state = self.unpack_object(state)
        if obj_state is not None and env is not None and motion_time is not None:
            obj_err = self.scene_object.compute_mira_error_tail(
                obj_state=obj_state,
                body_pos=body_pos,
                motion_time=motion_time,
                env=env,
            )
            if obj_err is not None:
                return torch.cat((human, obj_err), dim=-1)
        return human

    def bryson_loss_blocks(self, state: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Channel blocks for Bryson's-rule multi-step world-model supervision."""
        root_pos, root_rot, root_vel, root_avel, joint_rot, dof_vel = self.unpack(state)
        blocks = {
            "root_pos": root_pos,
            "root_ori": quat_to_tan_norm_diff(root_rot),
            "joint_ori": quat_to_tan_norm_diff(joint_rot).flatten(-2),
            "root_vel": root_vel,
            "root_avel": root_avel,
            "dof_vel": dof_vel,
        }
        obj_state = self.unpack_object(state)
        if obj_state is not None:
            blocks.update(self.scene_object.bryson_loss_blocks(obj_state))
        return blocks

"""Modular rigid-body scene-object adapters for MIRA's differentiable world model.

Decouples dynamic scene-object physics, observations, action mapping, and
object-contact MIRA error terms from the core humanoid kinematics so pure
humanoid tasks, static-scene tasks (Sofa Sit, Jump Down, Turning Run),
ball-interaction tasks (Soccer), and rigid-box manipulation tasks (Box Carry)
all share one unified world-model and BPTT architecture without ad-hoc hacks.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

import util.torch_util as torch_util


def env_has_scene_geometry(env) -> bool:
    """Return True when dynamics depend on global world (x, y) coordinates."""
    engine = getattr(env, "_engine", None)
    if getattr(engine, "_has_ground_mesh", False):
        return True
    if getattr(env, "_static_object_specs", None):
        return True
    if hasattr(env, "_ball_id") or hasattr(env, "_box_id"):
        return True
    return False


def _safe_norm(
    x: torch.Tensor, dim: int = -1, keepdim: bool = False, eps: float = 1e-8
) -> torch.Tensor:
    return torch.sqrt(torch.sum(x * x, dim=dim, keepdim=keepdim) + eps)


def _safe_abs(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return torch.sqrt(x * x + eps)


def _safe_exp_map_to_quat(rot_vec: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    theta = torch.sqrt(torch.sum(rot_vec * rot_vec, dim=-1, keepdim=True) + eps)
    scale = 0.5 * torch.sinc(theta / (2.0 * torch.pi))
    return F.normalize(torch.cat((rot_vec * scale, torch.cos(0.5 * theta)), dim=-1), dim=-1)


def _quat_to_tan_norm(q: torch.Tensor) -> torch.Tensor:
    x, y, z, w = q.unbind(-1)
    return torch.stack((
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y + z * w),
        2.0 * (x * z - y * w),
        2.0 * (x * z + y * w),
        2.0 * (y * z - x * w),
        1.0 - 2.0 * (x * x + y * y),
    ), dim=-1)


def _quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """Differentiable xyzw unit quaternion -> ``(..., 3, 3)`` rotation matrix."""
    x, y, z, w = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r0 = torch.stack((1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)), dim=-1)
    r1 = torch.stack((2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)), dim=-1)
    r2 = torch.stack((2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)), dim=-1)
    return torch.stack((r0, r1, r2), dim=-2)


def _rotation_obs(matrix: torch.Tensor) -> torch.Tensor:
    return torch.cat((matrix[..., :, 0], matrix[..., :, 2]), dim=-1)


def _safe_heading_quat_inv(q: torch.Tensor) -> torch.Tensor:
    x, y, z, w = q.unbind(-1)
    fx = 1.0 - 2.0 * (y * y + z * z)
    fy = 2.0 * (x * y + z * w)
    degenerate = (fx * fx + fy * fy) < 1e-10
    fx_safe = torch.where(degenerate, torch.ones_like(fx), fx)
    fy_safe = torch.where(degenerate, torch.zeros_like(fy), fy)
    half = -0.5 * torch.atan2(fy_safe, fx_safe)
    zeros = torch.zeros_like(half)
    return torch.stack((zeros, zeros, torch.sin(half), torch.cos(half)), dim=-1)


class SceneObjectAdapter(nn.Module):
    """Abstract interface for dynamic scene objects coupled to the humanoid."""

    state_dim: int = 0
    rep_dim: int = 0
    pred_dim: int = 0
    tracks_canonical_body: bool = False
    canonical_residual_dim: int = 0

    def default_nominal_errors(self) -> Dict[str, float]:
        return {}

    def ref_state_at(self, motion_time: torch.Tensor, env) -> Optional[torch.Tensor]:
        return None

    def canonical_signed_residual(
        self,
        obj_a: torch.Tensor,
        obj_b: torch.Tensor,
        ref_root_rot: torch.Tensor,
        env=None,
    ) -> Optional[torch.Tensor]:
        return None

    @torch.no_grad()
    def pack_from_env(self, env) -> Optional[torch.Tensor]:
        return None

    def represent(
        self, obj_state: torch.Tensor, root_pos: torch.Tensor, root_rot: torch.Tensor
    ) -> Optional[torch.Tensor]:
        return None

    def apply_prediction(
        self,
        obj_state: torch.Tensor,
        obj_pred: torch.Tensor,
        root_rot: torch.Tensor,
        dt: float,
        substep_coeff: float,
    ) -> Optional[torch.Tensor]:
        return None

    def bryson_loss_blocks(self, obj_state: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {}

    def map_action(
        self,
        action: torch.Tensor,
        motion_ids: torch.Tensor,
        motion_time: torch.Tensor,
        env,
    ) -> torch.Tensor:
        return action

    def compute_actor_obs_tail(
        self,
        obj_state: torch.Tensor,
        root_pos: torch.Tensor,
        root_rot: torch.Tensor,
        body_pos: torch.Tensor,
        motion_time: torch.Tensor,
        env,
    ) -> Optional[torch.Tensor]:
        return None


class NullSceneObjectAdapter(SceneObjectAdapter):
    """Zero-overhead adapter for pure humanoid and static-terrain/scene tasks."""

    state_dim: int = 0
    rep_dim: int = 0
    pred_dim: int = 0


class BallObjectAdapter(SceneObjectAdapter):
    """Dynamic ball adapter for ``SoccerEnv`` and ``CMUSoccerEnv``.

    Object state (6-D): ``ball_pos (3) | ball_vel (3)``.
    Dynamics prediction (3-D): ``dv_ball_local (3)`` in humanoid root frame.
    """

    state_dim: int = 6
    rep_dim: int = 6
    pred_dim: int = 3

    def default_nominal_errors(self) -> Dict[str, float]:
        return {"obj_pos": 0.03, "obj_vel": 0.5}

    @torch.no_grad()
    def pack_from_env(self, env) -> torch.Tensor:
        pos = env._engine.get_root_pos(env._ball_id)
        vel = env._engine.get_root_vel(env._ball_id)
        return torch.cat((pos, vel), dim=-1)

    def represent(
        self, obj_state: torch.Tensor, root_pos: torch.Tensor, root_rot: torch.Tensor
    ) -> torch.Tensor:
        ball_pos, ball_vel = obj_state[..., :3], obj_state[..., 3:6]
        root_inv = torch_util.quat_conjugate(root_rot)
        return torch.cat((
            torch_util.quat_rotate(root_inv, ball_pos - root_pos),
            torch_util.quat_rotate(root_inv, ball_vel),
        ), dim=-1)

    def apply_prediction(
        self,
        obj_state: torch.Tensor,
        obj_pred: torch.Tensor,
        root_rot: torch.Tensor,
        dt: float,
        substep_coeff: float,
    ) -> torch.Tensor:
        ball_pos, ball_vel = obj_state[..., :3], obj_state[..., 3:6]
        pred = obj_pred.clamp(-50.0, 50.0)
        dv_world = torch_util.quat_rotate(root_rot, pred[..., 0:3])
        next_vel = (ball_vel + dv_world).clamp(-40.0, 40.0)
        v_eff = ball_vel + substep_coeff * (next_vel - ball_vel)
        if pred.shape[-1] >= 6:
            v_eff = (v_eff + torch_util.quat_rotate(root_rot, pred[..., 3:6])).clamp(-40.0, 40.0)
        next_pos = ball_pos + v_eff * dt
        return torch.cat((next_pos, next_vel), dim=-1)

    def bryson_loss_blocks(self, obj_state: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {"obj_pos": obj_state[..., :3], "obj_vel": obj_state[..., 3:6]}

    def map_action(
        self,
        action: torch.Tensor,
        motion_ids: torch.Tensor,
        motion_time: torch.Tensor,
        env,
    ) -> torch.Tensor:
        low, high = env._action_bound_low, env._action_bound_high
        residual = (2.0 * (action - low) / (high - low) - 1.0).clamp(-1.0, 1.0)
        if hasattr(env, "_guide") and hasattr(env, "_residual_limit"):
            commands = env._guide["commands"]
            frames = (motion_time * env._reference_fps).round().long().clamp(0, len(commands) - 1)
            return commands[frames] + env._residual_limit * residual
        # Standard SoccerEnv pose-guide residual
        with torch.no_grad():
            guide_time = motion_time + env._guide_steps * env._engine.get_timestep()
            joint_rot = env._motion_lib.calc_motion_frame(motion_ids, guide_time)[4]
            guide = env._motion_lib.joint_rot_to_dof(joint_rot).clamp(low, high)
        available = torch.where(residual >= 0, high - guide, guide - low)
        return guide + residual * available

    def compute_actor_obs_tail(
        self,
        obj_state: torch.Tensor,
        root_pos: torch.Tensor,
        root_rot: torch.Tensor,
        body_pos: torch.Tensor,
        motion_time: torch.Tensor,
        env,
    ) -> torch.Tensor:
        ball_pos, ball_vel = obj_state[..., :3], obj_state[..., 3:6]
        heading = _safe_heading_quat_inv(root_rot)
        return torch.cat((
            torch_util.quat_rotate(heading, ball_pos - root_pos),
            torch_util.quat_rotate(heading, ball_vel),
        ), dim=-1)


class BoxCarryObjectAdapter(SceneObjectAdapter):
    """Dynamic rigid-box adapter for ``CarryEnv``.

    Object state (13-D): ``box_pos (3) | box_rot (4) | box_vel (3) | box_avel (3)``.
    Dynamics prediction (6-D): ``dv_box_local (3) | dw_box_local (3)`` in humanoid root frame.
    """

    state_dim: int = 13
    rep_dim: int = 15
    pred_dim: int = 6
    tracks_canonical_body: bool = True
    canonical_residual_dim: int = 12

    def __init__(self, env):
        super().__init__()
        names = env._kin_char_model.get_body_names()
        hand_ids = [names.index(name) for name in ("left_hand", "right_hand")]
        self.register_buffer("hand_ids", torch.tensor(hand_ids, dtype=torch.long))
        self.register_buffer("half_size", env._box_size.detach().clone().reshape(3) / 2.0)

    @torch.no_grad()
    def ref_state_at(self, motion_time: torch.Tensor, env) -> Optional[torch.Tensor]:
        ref = getattr(env, "_reference", None)
        if ref is None or not hasattr(ref, "box"):
            return None
        frame = ref.frame_at(motion_time)
        return ref.box[frame]

    def canonical_signed_residual(
        self,
        obj_a: torch.Tensor,
        obj_b: torch.Tensor,
        ref_root_rot: torch.Tensor,
        env=None,
    ) -> torch.Tensor:
        """Exact SE(3)-invariant 12-D signed T SE(3) residual for the carried box.

        Layout: ``[dp_box_ref (3), dtheta_box (3), dv_box_ref (3), dw_box_ref (3)]``.
        """
        from learning.mira.lie_kinematics import rotmat_to_quat, safe_quat_log, safe_quat_log_diff

        pa, qa, va, wa = obj_a[..., 0:3], obj_a[..., 3:7], obj_a[..., 7:10], obj_a[..., 10:13]
        pb, qb, vb, wb = obj_b[..., 0:3], obj_b[..., 3:7], obj_b[..., 7:10], obj_b[..., 10:13]
        q_inv = torch_util.quat_conjugate(ref_root_rot)
        dp = torch_util.quat_rotate(q_inv, pa - pb)
        dv = torch_util.quat_rotate(q_inv, va - vb)
        dw = torch_util.quat_rotate(q_inv, wa - wb)

        geom = getattr(env, "_geometry", None) if env is not None else None
        if geom is not None and hasattr(geom, "align_box_rotation"):
            _, _, rel = geom.align_box_rotation(qa, qb)
            dtheta = safe_quat_log(rotmat_to_quat(rel))
        else:
            dtheta = safe_quat_log_diff(qa, qb)
        return torch.cat((dp, dtheta, dv, dw), dim=-1)

    def default_nominal_errors(self) -> Dict[str, float]:
        return {
            "obj_pos": 0.02,
            "obj_ori": 0.05,
            "obj_vel": 0.3,
            "obj_avel": 1.0,
        }

    @torch.no_grad()
    def pack_from_env(self, env) -> torch.Tensor:
        pos = env._engine.get_root_pos(env._box_id)
        rot = torch_util.quat_pos(F.normalize(env._engine.get_root_rot(env._box_id), dim=-1))
        vel = env._engine.get_root_vel(env._box_id)
        avel = env._engine.get_root_ang_vel(env._box_id)
        return torch.cat((pos, rot, vel, avel), dim=-1)

    def represent(
        self, obj_state: torch.Tensor, root_pos: torch.Tensor, root_rot: torch.Tensor
    ) -> torch.Tensor:
        pos, rot, vel, avel = (
            obj_state[..., 0:3],
            obj_state[..., 3:7],
            obj_state[..., 7:10],
            obj_state[..., 10:13],
        )
        root_inv = torch_util.quat_conjugate(root_rot)
        return torch.cat((
            torch_util.quat_rotate(root_inv, pos - root_pos),
            _quat_to_tan_norm(torch_util.quat_mul(root_inv, rot)),
            torch_util.quat_rotate(root_inv, vel),
            torch_util.quat_rotate(root_inv, avel),
        ), dim=-1)

    def apply_prediction(
        self,
        obj_state: torch.Tensor,
        obj_pred: torch.Tensor,
        root_rot: torch.Tensor,
        dt: float,
        substep_coeff: float,
    ) -> torch.Tensor:
        pos, rot, vel, avel = (
            obj_state[..., 0:3],
            obj_state[..., 3:7],
            obj_state[..., 7:10],
            obj_state[..., 10:13],
        )
        pred = obj_pred.clamp(-50.0, 50.0)
        dv_world = torch_util.quat_rotate(root_rot, pred[..., 0:3])
        dw_world = torch_util.quat_rotate(root_rot, pred[..., 3:6])

        next_vel = (vel + dv_world).clamp(-30.0, 30.0)
        next_avel = (avel + dw_world).clamp(-40.0, 40.0)
        v_eff = vel + substep_coeff * (next_vel - vel)
        w_eff = avel + substep_coeff * (next_avel - avel)
        if pred.shape[-1] >= 12:
            v_eff = (v_eff + torch_util.quat_rotate(root_rot, pred[..., 6:9])).clamp(-30.0, 30.0)
            w_eff = (w_eff + torch_util.quat_rotate(root_rot, pred[..., 9:12])).clamp(-40.0, 40.0)
        next_pos = pos + v_eff * dt
        next_rot = F.normalize(
            torch_util.quat_mul(_safe_exp_map_to_quat(w_eff * dt), rot), dim=-1
        )
        return torch.cat((next_pos, next_rot, next_vel, next_avel), dim=-1)

    def bryson_loss_blocks(self, obj_state: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {
            "obj_pos": obj_state[..., 0:3],
            "obj_ori": _quat_to_tan_norm(obj_state[..., 3:7]),
            "obj_vel": obj_state[..., 7:10],
            "obj_avel": obj_state[..., 10:13],
        }

    def map_action(
        self,
        action: torch.Tensor,
        motion_ids: torch.Tensor,
        motion_time: torch.Tensor,
        env,
    ) -> torch.Tensor:
        if not getattr(env, "_reference_centered_action", False):
            return action
        low, high = env._action_bound_low, env._action_bound_high
        residual = 2.0 * (action - low) / (high - low) - 1.0
        frame = (env._reference.frame_at(motion_time) + env._action_preview).clamp_max(
            len(env._reference.dof_pos) - 1
        )
        guide = env._reference.dof_pos[frame].clamp(low, high)
        return guide + residual * torch.where(residual >= 0, high - guide, guide - low)

    def compute_actor_obs_tail(
        self,
        obj_state: torch.Tensor,
        root_pos: torch.Tensor,
        root_rot: torch.Tensor,
        body_pos: torch.Tensor,
        motion_time: torch.Tensor,
        env,
    ) -> torch.Tensor:
        pos, rot, vel, avel = (
            obj_state[..., 0:3],
            obj_state[..., 3:7],
            obj_state[..., 7:10],
            obj_state[..., 10:13],
        )
        heading = _safe_heading_quat_inv(root_rot)
        hands = body_pos[..., self.hand_ids, :]
        frame = env._reference.frame_at(motion_time)
        target = env._reference.box[frame]
        ref_pos = target[..., :3]

        actual_rot, ref_rot, residual_rot = env._geometry.align_box_rotation(rot, target[..., 3:7])
        local_hands = (hands - pos.unsqueeze(-2)) @ actual_rot
        ref_hands = (env._reference.hand_pos[frame] - ref_pos.unsqueeze(-2)) @ ref_rot

        obs = torch.cat((
            torch_util.quat_rotate(heading, pos - root_pos),
            _rotation_obs(torch_util.quat_to_matrix(heading) @ actual_rot),
            torch_util.quat_rotate(heading, vel),
            torch_util.quat_rotate(heading, avel),
            torch_util.quat_rotate(heading, ref_pos - pos),
            _rotation_obs(residual_rot),
            local_hands.flatten(-2),
            (ref_hands - local_hands).flatten(-2),
        ), dim=-1)
        if getattr(env, "_box_motion_preview", False):
            preview_frame = (frame + env._box_preview_steps).clamp_max(len(env._reference.box) - 1)
            preview = env._reference.box[preview_frame]
            obs = torch.cat((
                obs,
                torch_util.quat_rotate(heading, preview[..., :3] - pos),
                torch_util.quat_rotate(heading, preview[..., 7:10] - vel),
            ), dim=-1)
        return obs


def build_scene_object_adapter(env) -> SceneObjectAdapter:
    """Auto-detect dynamic rigid-body objects in ``env`` and build the matching adapter."""
    if getattr(env, "tracks_box", False) and hasattr(env, "_box_id"):
        return BoxCarryObjectAdapter(env)
    if hasattr(env, "_ball_id"):
        return BallObjectAdapter()
    return NullSceneObjectAdapter()

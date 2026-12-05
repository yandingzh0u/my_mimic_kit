"""MIRA monotone 1-Lipschitz physical-error geometry and normalization.

Components:
  - ``PositiveDiagonalRescaling``: Non-residual positive diagonal 1-Lipschitz
    layer parametrization (Araujo et al., ICLR 2023, Thm. 1 & App. C.3).
  - ``MixedELU`` & ``positive_diagonal_linear``: Componentwise monotone CMNN
    layers (Runje & Shankaranarayana, ICML 2023, Eqs. 4-6).
  - ``ADDPairErrorMetrics``: 64-D (or carry-extended) physical-error extractor
    from paired policy/reference ADD observations.
  - ``PhysicalErrorNormalizer``: Per-group historical RMS error normalizer.
  - ``softplus_disc_reward``: Smooth, strictly monotone, 1-Lipschitz BPTT
    reward mapping ``softplus(d + margin)``.
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils import parametrize

from learning.diff_normalizer import DiffNormalizer
from util.carry_geometry import CarryGeometry
import util.torch_util as torch_util


MONOTONE_SCHEMA_VERSION = 4
HIDDEN_WIDTHS = (341, 512)
METRIC_NAMES = (
    "root_pos", "root_rot", "body_pos", "body_rot",
    "dof_vel", "root_vel", "root_ang_vel",
)
FEATURE_DIM = 64
FEATURE_SLICES = {
    "root_pos": slice(0, 1),
    "root_rot": slice(1, 2),
    "body_pos": slice(2, 16),
    "body_rot": slice(16, 30),
    "dof_vel": slice(30, 58),
    "root_vel": slice(58, 61),
    "root_ang_vel": slice(61, 64),
}
EXPECTED_GROUPS = (
    ("root_pos", tuple(range(0, 3))),
    ("root_rot", tuple(range(3, 9))),
    ("body_pos", tuple(range(93, 138))),
    ("body_rot", tuple(range(9, 93))),
    ("root_vel", tuple(range(138, 141))),
    ("root_ang_vel", tuple(range(141, 144))),
    ("dof_vel", tuple(range(144, 172))),
)
CARRY_FEATURE_SLICES = dict(
    FEATURE_SLICES,
    box_pos=slice(64, 65),
    box_rot=slice(65, 66),
    left_grip=slice(66, 67),
    right_grip=slice(67, 68),
)
CARRY_GROUPS = EXPECTED_GROUPS + (
    ("box_pos", (172, 173, 174)),
    ("box_rot", (175, 176, 177, 178)),
)
CARRY_VELOCITY_FEATURE_SLICES = dict(CARRY_FEATURE_SLICES, box_vel=slice(68, 69))
CARRY_VELOCITY_GROUPS = CARRY_GROUPS + (("box_vel", (179, 180, 181)),)


def physical_feature_slices(env):
    if not getattr(env, "tracks_box", False):
        return FEATURE_SLICES
    if getattr(env, "tracks_box_velocity", False):
        return CARRY_VELOCITY_FEATURE_SLICES
    return CARRY_FEATURE_SLICES


def aggregate_error_metrics(features: torch.Tensor) -> torch.Tensor:
    """Reconstruct the seven standard tracking metrics from 64-D features."""
    if features.shape[-1] != FEATURE_DIM:
        raise ValueError("Physical error aggregation expects 64 features")
    return torch.stack((
        features[..., 0],
        features[..., 1],
        features[..., 2:16].sum(-1) / 15,
        (features[..., 1] + features[..., 16:30].sum(-1)) / 15,
        features[..., 30:58].mean(-1),
        features[..., 58:61].mean(-1),
        features[..., 61:64].mean(-1),
    ), -1)


def aggregate_physical_groups(features: torch.Tensor) -> torch.Tensor:
    human = aggregate_error_metrics(features[..., :FEATURE_DIM])
    if features.shape[-1] == FEATURE_DIM:
        return human
    return torch.cat((human, features[..., FEATURE_DIM:]), dim=-1)


def softplus_disc_reward(
    logits: torch.Tensor,
    max_val: float = 9.21034,
    margin: float = 0.0,
) -> torch.Tensor:
    """Smooth, strictly monotone, 1-Lipschitz reward ``softplus(d + margin)``.

    Preserves strict monotonicity (d/dz <= 0), strict 1-Lipschitz slope
    (||d/dz||_2 <= 1), and positivity while preventing exponential gradient
    vanishing on high-error frames where ``d < -1.5``.
    """
    return F.softplus(logits + margin).clamp_max(max_val + max(margin, 0.0))


def _physical_rotation_quat(tan_norm: torch.Tensor) -> torch.Tensor:
    """Decode a 6D rotation to unit xyzw quaternion without pi-singularity."""
    matrix = torch_util.tan_norm_to_matrix(tan_norm)
    m00, m01, m02 = matrix[..., 0, :].unbind(-1)
    m10, m11, m12 = matrix[..., 1, :].unbind(-1)
    m20, m21, m22 = matrix[..., 2, :].unbind(-1)
    diagonals = torch.stack((
        1 + m00 + m11 + m22,
        1 + m00 - m11 - m22,
        1 - m00 + m11 - m22,
        1 - m00 - m11 + m22,
    ), -1)
    candidates = torch.stack((
        torch.stack((diagonals[..., 0], m21 - m12, m02 - m20, m10 - m01), -1),
        torch.stack((m21 - m12, diagonals[..., 1], m10 + m01, m02 + m20), -1),
        torch.stack((m02 - m20, m10 + m01, diagonals[..., 2], m12 + m21), -1),
        torch.stack((m10 - m01, m20 + m02, m21 + m12, diagonals[..., 3]), -1),
    ), -2)
    selected = diagonals.argmax(-1)
    indices = selected[..., None, None].expand(selected.shape + (1, 4))
    wxyz = F.normalize(candidates.gather(-2, indices).squeeze(-2), dim=-1)
    return torch.cat((wxyz[..., 1:], wxyz[..., :1]), -1)


class PositiveWeight(nn.Module):
    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        return weight.abs()


class PositiveDiagonalRescaling(nn.Module):
    """Preserve positivity and bound the effective L2 operator norm by 1."""

    def __init__(self, in_features: int, *, device=None, dtype=None):
        super().__init__()
        self.log_q = nn.Parameter(torch.zeros(in_features, device=device, dtype=dtype))

    @torch.no_grad()
    def initialize_from_weight(self, positive: torch.Tensor) -> None:
        """Initialize q to a right Perron vector so initial scaling matches SN."""
        if positive.ndim != 2 or positive.shape[1] != self.log_q.numel():
            raise ValueError("Diagonal normalization expects a matching [out,in] matrix")
        matrix = positive.detach().to(device="cpu", dtype=torch.float64)
        if not torch.isfinite(matrix).all() or (matrix < 0).any():
            raise ValueError("Diagonal normalization requires finite nonnegative weights")
        maximum = matrix.max()
        if maximum == 0:
            self.log_q.zero_()
            return
        matrix = matrix / maximum
        q = torch.ones(matrix.shape[1], dtype=matrix.dtype)
        q = q / q.norm()
        for _ in range(128):
            updated = matrix.T @ (matrix @ q)
            updated = updated / updated.norm().clamp_min(torch.finfo(matrix.dtype).tiny)
            converged = (updated - q).abs().max() <= 1e-13
            q = updated
            if converged:
                break
        values = q.clamp_min(torch.finfo(q.dtype).tiny).log()
        values -= values.mean()
        self.log_q.copy_(values.to(self.log_q))

    def forward(self, positive: torch.Tensor) -> torch.Tensor:
        if positive.ndim != 2 or positive.shape[1] != self.log_q.numel():
            raise ValueError("Diagonal normalization expects [out,in] weights")
        if not bool(torch.any(positive > 0)):
            return positive * 0 + self.log_q.sum() * 0
        tiny = torch.finfo(positive.dtype).tiny
        maximum = positive.detach().amax().clamp_min(tiny)
        scaled = positive / maximum
        mask = positive > 0
        log_p = scaled.clamp_min(tiny).log()
        sentinel = torch.finfo(positive.dtype).min / 4
        masked_log_p = torch.where(mask, log_p, torch.full_like(log_p, sentinel))
        log_q = self.log_q - self.log_q.detach().amax()
        log_pq = torch.logsumexp(masked_log_p + log_q.unsqueeze(0), dim=1)
        log_gram_q = torch.logsumexp(masked_log_p + log_pq.unsqueeze(1), dim=0)
        column_has_mass = mask.any(dim=0)
        row_has_mass = mask.any(dim=1)
        safe_log_p = torch.where(mask, log_p, torch.zeros_like(log_p))
        safe_log_gram_q = torch.where(
            column_has_mass, log_gram_q, torch.zeros_like(log_gram_q)
        )
        raw_log_effective = safe_log_p + 0.5 * (log_q - safe_log_gram_q).unsqueeze(0)
        log_effective = torch.where(
            mask, raw_log_effective, torch.zeros_like(raw_log_effective)
        )
        effective = log_effective.exp()
        return torch.where(mask & row_has_mass.unsqueeze(1), effective, torch.zeros_like(effective))


def positive_diagonal_linear(in_features: int, out_features: int, bias: bool = True) -> nn.Linear:
    layer = nn.Linear(in_features, out_features, bias=bias)
    parametrize.register_parametrization(layer, "weight", PositiveWeight())
    normalization = PositiveDiagonalRescaling(
        in_features, device=layer.weight.device, dtype=layer.weight.dtype
    )
    normalization.initialize_from_weight(layer.weight)
    parametrize.register_parametrization(layer, "weight", normalization)
    return layer


class MixedELU(nn.Module):
    """Equal 3-way split: convex, concave, and saturating monotone activations."""

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        convex, concave, saturated = torch.tensor_split(values, 3, dim=-1)
        saturated = torch.where(
            saturated < 0,
            F.elu(saturated + 1) - 1,
            -F.elu(1 - saturated) + 1,
        )
        return torch.cat((F.elu(convex), -F.elu(-concave), saturated), -1)


class ADDPairErrorMetrics(nn.Module):
    """Recover non-negative physical error channels from paired ADD observations."""

    def __init__(self, env):
        super().__init__()
        self.tracks_box = getattr(env, "tracks_box", False)
        self.feature_slices = physical_feature_slices(env)
        self.tracks_box_velocity = "box_vel" in self.feature_slices
        self.grip_release_aware = self.tracks_box and getattr(env, "grip_release_aware", False)
        if self.tracks_box_velocity:
            expected_groups = CARRY_VELOCITY_GROUPS
        else:
            expected_groups = CARRY_GROUPS if self.tracks_box else EXPECTED_GROUPS
        if self.grip_release_aware:
            first = expected_groups[-1][1][-1] + 1
            expected_groups += (("active_grips", (first, first + 1)),)
        self.obs_dim = sum(len(indices) for _, indices in expected_groups)
        self.feature_dim = max(part.stop for part in self.feature_slices.values())
        self.metric_names = tuple(self.feature_slices)
        groups = tuple((name, tuple(indices)) for name, indices in env.get_disc_error_groups())
        if (
            tuple(env.get_disc_obs_space().shape) != (self.obs_dim,)
            or groups != expected_groups
            or not getattr(env, "_global_obs", False)
            or env.get_num_disc_obs_steps() != 1
        ):
            raise ValueError(
                f"MIRA requires global, one-frame, {self.obs_dim}D paired ADD observations"
            )
        char = env._kin_char_model
        if char.get_num_joints() != 15 or char.get_dof_size() != 28:
            raise ValueError("MIRA requires the 15-body/28-DOF humanoid")
        parents = tuple(int(char.get_parent_id(j)) for j in range(1, 15))
        if any(parent < 0 or parent >= j for j, parent in enumerate(parents, 1)):
            raise ValueError("Character rotations require a topologically ordered parent tree")
        self._parents = parents
        self.register_buffer("parent_ids", torch.tensor(parents, dtype=torch.long))
        self.register_buffer("local_rotations", char._local_rotation.detach().clone())
        if self.tracks_box:
            self._carry_geometry = CarryGeometry(env._box_size)
            names = char.get_body_names()
            self._hand_indices = [names.index(name) for name in ("left_hand", "right_hand")]

    def _body_rotations(self, obs: torch.Tensor) -> torch.Tensor:
        root = _physical_rotation_quat(obs[..., 3:9])
        joints = _physical_rotation_quat(obs[..., 9:93].reshape(-1, 14, 6))
        rotations = [root]
        for joint, parent in enumerate(self._parents, 1):
            local = self.local_rotations[joint].expand_as(joints[:, joint - 1])
            child = torch_util.quat_mul(local, joints[:, joint - 1])
            rotations.append(torch_util.quat_mul(rotations[parent], child))
        return torch.stack(rotations, dim=-2)

    def forward(self, policy: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        if policy.ndim != 2 or policy.shape[-1] != self.obs_dim or reference.shape != policy.shape:
            raise ValueError(
                f"Expected matching [N,{self.obs_dim}] policy and reference observations"
            )
        if policy.shape[0] == 0:
            return policy.new_zeros((0, self.feature_dim))
        delta = reference - policy
        rotations = self._body_rotations(torch.cat((policy, reference), 0))
        policy_rot, reference_rot = rotations.split(policy.shape[0], 0)
        angles = torch_util.quat_diff_angle(policy_rot, reference_rot).abs()
        human = torch.cat((
            delta[:, :3].norm(dim=-1, keepdim=True),
            angles[:, :1],
            delta[:, 93:138].reshape(-1, 15, 3)[:, 1:].norm(dim=-1),
            angles[:, 1:],
            delta[:, 144:172].abs(),
            delta[:, 138:141].abs(),
            delta[:, 141:144].abs(),
        ), -1)
        if not self.tracks_box:
            return human
        policy_hands = policy[:, 93:138].reshape(-1, 15, 3)[:, self._hand_indices] + policy[:, None, :3]
        reference_hands = (
            reference[:, 93:138].reshape(-1, 15, 3)[:, self._hand_indices] + reference[:, None, :3]
        )
        carry = self._carry_geometry(
            policy[:, 172:179], reference[:, 172:179], policy_hands, reference_hands
        )
        if self.grip_release_aware:
            carry = torch.cat((carry[:, :2], carry[:, 2:].masked_fill(reference[:, -2:] == 0, 0)), -1)
        if self.tracks_box_velocity:
            box_velocity_error = delta[:, 179:182].norm(dim=-1, keepdim=True)
            return torch.cat((human, carry, box_velocity_error), -1)
        return torch.cat((human, carry), -1)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        for name in ("parent_ids", "local_rotations"):
            saved = state_dict.get(prefix + name)
            if saved is not None and not torch.equal(saved.cpu(), getattr(self, name).cpu()):
                error_msgs.append("Monotone physical-error character schema differs: " + prefix + name)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )


class PhysicalErrorNormalizer(DiffNormalizer):
    """Per-group historical error normalizer with fixed sqrt(group_dim) RMS scaling."""

    def __init__(
        self,
        device,
        dtype=torch.float,
        feature_slices=FEATURE_SLICES,
        *,
        group_size_scaling: bool = True,
    ):
        self._feature_dim = max(part.stop for part in feature_slices.values())
        metric_names = tuple(feature_slices)
        super().__init__((len(metric_names),), device=device, dtype=dtype)
        feature_groups = torch.empty(self._feature_dim, device=device, dtype=torch.long)
        for index, part in enumerate(feature_slices.values()):
            feature_groups[part] = index
        self.register_buffer("_feature_groups", feature_groups)
        group_dims = torch.tensor(
            [part.stop - part.start for part in feature_slices.values()],
            device=device,
            dtype=dtype,
        )
        self.register_buffer(
            "_group_sqrt_dims",
            group_dims.sqrt() if group_size_scaling else torch.ones_like(group_dims),
        )

    def record(self, features: torch.Tensor):
        super().record(aggregate_physical_groups(features))

    def _feature_scales(self) -> torch.Tensor:
        return (
            self._mean_abs.clamp_min(self._min_diff)[self._feature_groups]
            * self._group_sqrt_dims[self._feature_groups]
        )

    def normalize(self, features: torch.Tensor) -> torch.Tensor:
        if features.shape[-1] != self._feature_dim:
            raise ValueError(f"Expected {self._feature_dim} physical errors")
        normalized = features / self._feature_scales()
        return normalized.clamp(-self._clip, self._clip).type(self.dtype)

    def unnormalize(self, normalized: torch.Tensor) -> torch.Tensor:
        if normalized.shape[-1] != self._feature_dim:
            raise ValueError(f"Expected {self._feature_dim} physical errors")
        return (normalized * self._feature_scales()).type(self.dtype)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        saved = state_dict.get(prefix + "_feature_groups")
        if saved is None or not torch.equal(saved.cpu(), self._feature_groups.cpu()):
            error_msgs.append("Cannot load a different physical normalizer feature schema")
        saved_dims = state_dict.get(prefix + "_group_sqrt_dims")
        if saved_dims is None or not torch.equal(saved_dims.cpu(), self._group_sqrt_dims.cpu()):
            error_msgs.append("Cannot load a different physical normalizer group geometry")
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

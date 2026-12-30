"""Core building blocks for MIRA (EqL2 Smooth-ICNN Symmetric ADD Discriminator + 68-D Differentiable World Model BPTT)."""

from learning.mira.lie_kinematics import (
    LieGenCoordRepresentation,
    calc_heading_quat_inv_diff,
    quat_to_tan_norm_diff,
    rotmat_to_quat,
    safe_abs,
    safe_axis_angle_to_quat,
    safe_exp_map_to_quat,
    safe_norm,
    safe_quat_geodesic_angle,
    safe_quat_log,
    safe_quat_log_diff,
)
from learning.mira.monotone import (
    MONOTONE_SCHEMA_VERSION,
    ResidualReplayBuffer,
    SymmetricADDDiscriminator,
    build_equal_grad_scales,
)
from learning.mira.muon import HybridMuonAdam, MuonOptimizer, build_ln_gelu_mlp
from learning.mira.return_sampler import PhaseReturnSampler
from learning.mira.scene_objects import (
    BallObjectAdapter,
    BoxCarryObjectAdapter,
    NullSceneObjectAdapter,
    SceneObjectAdapter,
    build_scene_object_adapter,
    env_has_scene_geometry,
)
from learning.mira.world_model import (
    CircularTrajectoryBuffer,
    DynamicsModel,
    RunningNorm,
    compute_gae_returns,
    compute_gaussian_tracking_reward,
    compute_soft_termination,
    prefetch_reference_horizon,
)

__all__ = [
    "BallObjectAdapter",
    "BoxCarryObjectAdapter",
    "CircularTrajectoryBuffer",
    "DynamicsModel",
    "HybridMuonAdam",
    "LieGenCoordRepresentation",
    "MONOTONE_SCHEMA_VERSION",
    "MuonOptimizer",
    "NullSceneObjectAdapter",
    "PhaseReturnSampler",
    "ResidualReplayBuffer",
    "RunningNorm",
    "SceneObjectAdapter",
    "SymmetricADDDiscriminator",
    "build_equal_grad_scales",
    "build_ln_gelu_mlp",
    "build_scene_object_adapter",
    "calc_heading_quat_inv_diff",
    "compute_gae_returns",
    "compute_gaussian_tracking_reward",
    "compute_soft_termination",
    "env_has_scene_geometry",
    "prefetch_reference_horizon",
    "quat_to_tan_norm_diff",
    "rotmat_to_quat",
    "safe_abs",
    "safe_axis_angle_to_quat",
    "safe_exp_map_to_quat",
    "safe_norm",
    "safe_quat_geodesic_angle",
    "safe_quat_log",
    "safe_quat_log_diff",
]

"""MIRA: Zero-Bias Monotone Minimax Discriminator and differentiable world-model BPTT.

Tracking is measured in cumulative Eq. (6) normalized SO(3)-invariant physical errors.
The zero-bias, zero-GP, zero-SVD Symmetric Schur + Monotone Residual + FullSort discriminator
plays the exact Eq. 2-4 zero-sum minimax game (Real = 0) and defines the same bit-scale reward
law for real and imagined transitions.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch

import envs.base_env as base_env
import learning.base_agent as base_agent
from learning.mira import (
    CircularTrajectoryBuffer,
    HybridMuonAdam,
    LieGenCoordRepresentation,
    PhaseReturnSampler,
    ResidualReplayBuffer,
    compute_gae_returns,
    compute_gaussian_tracking_reward,
    compute_gaussian_tracking_reward_from_metrics,
    compute_soft_termination,
    prefetch_reference_horizon,
)
from learning.mira_model import MIRAModel, MONOTONE_SCHEMA_VERSION


class MIRAAgent(base_agent.BaseAgent):
    """MIRA agent with an Even-ICNN discriminator, BPTT, Muon and ReturnSampler."""

    CHECKPOINT_AGENT_ALIASES = ("SuperMimicAgent",)

    @property
    def _dynamics(self):
        return self._model.dynamics

    @property
    def _rep(self) -> LieGenCoordRepresentation:
        return self._model.dynamics.representation

    # ------------------------------------------------------------------
    # Configuration & Module Construction
    # ------------------------------------------------------------------

    def _load_params(self, config: dict) -> None:
        super()._load_params(config)

        # Reward mode: "mira" (124-D Even-ICNN discriminator) or
        # "gaussian" (SuperMimic handcrafted Gaussian-kernel baseline on 34-D Bryson WM)
        self._reward_mode = str(config.get("reward_mode", "mira")).lower()
        if self._reward_mode not in ("mira", "gaussian"):
            raise ValueError(f"Unsupported reward_mode: {self._reward_mode}")

        # World-model & trajectory replay parameters
        self._traj_buffer_size = int(config.get("traj_buffer_size", 256))
        decimation = config.get("decimation", None)
        self._decimation = int(decimation) if decimation is not None else None
        self._include_root_xy = config.get("include_root_xy", "auto")
        self._spherical_right_mul = bool(config.get("spherical_right_mul", True))

        self._wm_lr = float(config.get("wm_lr", 3e-4))
        self._wm_horizon = int(config.get("wm_horizon", 8))
        self._wm_batch_size = int(config.get("wm_batch_size", 1024))
        self._wm_batches_per_cycle = int(config.get("wm_batches_per_cycle", 14))
        self._wm_warmup_batches = int(config.get("wm_warmup_batches", 80))

        # The two buffers hold prediction defects (Real = p_WM^1) and actual tracking residuals (Fake = p_pi).
        self._disc_lr = float(config.get("disc_lr", 1e-3))
        self._disc_updates_per_iter = int(config.get("disc_updates_per_iter", 8))
        self._disc_warmup_steps = int(config.get("disc_warmup_steps", 120))
        self._disc_batch_size = int(config.get("disc_batch_size", 1024))
        self._disc_buffer_size = int(config.get("disc_buffer_size", 200000))

        # Bryson nominal weights (used ONLY by SuperMimic gaussian baseline & wm_bryson_ref logging)
        self._bryson_weights = {
            "root_pos": 1.0 / (float(config.get("nominal_error_root_pos", 0.01)) ** 2),
            "root_ori": 1.0 / (float(config.get("nominal_error_root_ori", 0.02)) ** 2),
            "joint_ori": 1.0 / (float(config.get("nominal_error_joint_ori", 0.1)) ** 2),
            "root_vel": 1.0 / (float(config.get("nominal_error_root_vel", 0.25)) ** 2),
            "root_avel": 1.0 / (float(config.get("nominal_error_root_avel", 0.75)) ** 2),
            "dof_vel": 1.0 / (float(config.get("nominal_error_dof_vel", 1.5)) ** 2),
        }

        # Differentiable BPTT actor-critic parameters (Muon + cosine LR)
        self._policy_lr = float(config.get("policy_lr", 2e-4))
        self._critic_lr = float(config.get("critic_lr", 2e-4))
        self._lr_min_ratio = float(config.get("lr_min_ratio", 0.15))
        self._lr_decay_iters = int(config.get("lr_decay_iters", 400))
        self._policy_beta2 = float(config.get("policy_beta2", 0.95))
        self._policy_horizon = int(config.get("policy_horizon", 12))
        self._policy_batch_size = int(config.get("policy_batch_size", 1024))
        self._policy_batches_per_cycle = int(config.get("policy_batches_per_cycle", 2))
        self._updates_per_iter = int(config.get("updates_per_iter", 4))
        self._td_lambda = float(config.get("td_lambda", 0.95))
        self._survival_masking = bool(config.get("survival_masking", True))
        self._termination_softness = float(config.get("termination_softness", 0.05))
        self._grad_clip_norm = float(config.get("grad_clip_norm", 1.0))
        self._grad_clip_value = float(config.get("grad_clip_value", 0.1))
        self._action_bound_weight = float(config.get("action_bound_weight", 1.0))
        self._action_rate_weight = float(config.get("action_rate_weight", 0.01))
        self._collect_action_noise = float(config.get("collect_action_noise", 0.02))
        self._critic_epochs = int(config.get("critic_epochs", 5))
        self._critic_minibatches = int(config.get("critic_minibatches", 4))

        # Adaptive hard-phase RSI (ReturnSampler)
        self._rs_bins = int(config.get("return_sampler_bins", 20))
        self._rs_steepness = float(config.get("return_sampler_steepness", 15.0))
        self._rs_explore = float(config.get("return_sampler_explore", 0.4))
        self._rs_keep = float(config.get("return_sampler_keep", 0.1))
        self._rs_memory = int(config.get("return_sampler_memory", 256))

        self._wm_warmed_up = False

    def _build_normalizers(self) -> None:
        super()._build_normalizers()

    def _build_model(self, config: dict) -> None:
        rep = LieGenCoordRepresentation(
            env=self._env,
            decimation=self._decimation,
            include_root_xy=self._include_root_xy,
            spherical_right_mul=self._spherical_right_mul,
            quadrature_defect=(self._reward_mode != "gaussian"),
        )
        self._model = MIRAModel(
            config=config["model"],
            env=self._env,
            representation=rep,
        )
        # Register Bryson's-rule weights for any coupled dynamic scene objects (ball / box)
        for name, nom_err in self._rep.scene_object.default_nominal_errors().items():
            key = f"nominal_error_{name}"
            self._bryson_weights[name] = 1.0 / (float(config.get(key, nom_err)) ** 2)

    def _build_optimizer(self, config: dict) -> None:
        self._actor_optimizer = HybridMuonAdam(
            modules=[self._model._actor_layers, self._model._action_dist],
            lr=self._policy_lr,
            betas=(0.9, self._policy_beta2),
            device=str(self._device),
        )
        self._critic_optimizer = HybridMuonAdam(
            modules=[self._model._critic_layers, self._model._critic_out],
            lr=self._critic_lr,
            device=str(self._device),
        )
        self._wm_optimizer = HybridMuonAdam(
            modules=[self._model.dynamics],
            lr=self._wm_lr,
            device=str(self._device),
        )
        self._disc_optimizer = torch.optim.Adam(
            self._model.get_disc_params(),
            lr=self._disc_lr,
        )

    def _get_optimizers(self) -> dict:
        opts = {
            "actor": self._actor_optimizer,
            "critic": self._critic_optimizer,
            "wm": self._wm_optimizer,
        }
        if self._reward_mode != "gaussian":
            opts["disc"] = self._disc_optimizer
        return opts

    def _sync_optimizer(self) -> None:
        return

    def _get_exp_buffer_length(self) -> int:
        return self._steps_per_iter

    def _build_exp_buffer(self, config: dict) -> None:
        super()._build_exp_buffer(config)
        num_envs = self.get_num_envs()
        action_dim = int(self.get_action_size())
        dev = torch.device(self._device)
        self._traj_buffer = CircularTrajectoryBuffer(
            num_envs=num_envs,
            capacity=self._traj_buffer_size,
            state_dim=self._rep.full_state_dim,
            action_dim=action_dim,
            device=dev,
        )
        self._disc_fake_buf = ResidualReplayBuffer(
            capacity=self._disc_buffer_size,
            dim=self._rep.canonical_residual_dim,
            device=dev,
        )
        self._prev_env_action = torch.zeros((num_envs, action_dim), device=self._device)
        self._return_sampler = PhaseReturnSampler(
            num_envs=num_envs,
            bin_count=self._rs_bins,
            horizon=self._steps_per_iter,
            gamma=float(self._discount),
            memory=self._rs_memory,
            steepness=self._rs_steepness,
            explore=self._rs_explore,
            keep=self._rs_keep,
            v_max=self._max_step_reward() / max(1.0 - float(self._discount), 1e-4),
            device=dev,
        )
        self._return_sampler.attach_to_env(self._env)

    # ------------------------------------------------------------------
    # Rollout Collection & PhysX Outlier Protection
    # ------------------------------------------------------------------

    @staticmethod
    def _is_sane(x: torch.Tensor, limit: float = 200.0) -> torch.Tensor:
        return torch.isfinite(x).all(dim=-1) & (x.abs().max(dim=-1).values < limit)

    def _reset_envs(self, env_ids=None):
        if (
            env_ids is None
            and self._mode == base_agent.AgentMode.TRAIN
            and hasattr(self, "_traj_buffer")
        ):
            self._traj_buffer.mark_seam()
            self._prev_env_action.zero_()
        return super()._reset_envs(env_ids)

    def _init_iter(self) -> None:
        super()._init_iter()
        self._exp_buffer.reset()
        self._iter_states: List[torch.Tensor] = []
        self._iter_actions: List[torch.Tensor] = []
        self._iter_obj_deltas: List[torch.Tensor] = []
        self._iter_bad_env_count = 0

    def _decide_action(self, obs, info):
        obs_safe = torch.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
        norm_obs = self._obs_norm.normalize(obs_safe)
        norm_a = self._model.eval_actor(norm_obs).mode
        if self._mode == base_agent.AgentMode.TRAIN and self._collect_action_noise > 0.0:
            norm_a = norm_a + self._collect_action_noise * torch.randn_like(norm_a)
        norm_a = torch.nan_to_num(norm_a, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0).detach()
        return self._a_norm.unnormalize(norm_a), {}

    def _record_data_pre_step(self, obs, info, action, action_info) -> None:
        finite_obs = self._is_sane(obs, 200.0)
        state = self._rep.pack_from_env(self._env)
        self._pending_finite = finite_obs & self._is_sane(state, 200.0)

        obs_clean = torch.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0).clamp(-200.0, 200.0)
        state_clean = torch.nan_to_num(state, nan=0.0, posinf=0.0, neginf=0.0).clamp(-200.0, 200.0)
        action_clean = torch.nan_to_num(action.detach(), nan=0.0, posinf=0.0, neginf=0.0)

        self._exp_buffer.record("obs", obs_clean)
        self._exp_buffer.record("action", action_clean)
        get_phase = getattr(self._env, "get_motion_phase", None)
        if get_phase is not None:
            self._exp_buffer.record("diag_phase", get_phase().detach())
        if self._need_normalizer_update() and self._pending_finite.any():
            self._obs_norm.record(obs[self._pending_finite])

        self._pending_state = state_clean
        self._pending_action = action_clean
        self._pending_motion_id = self._env._motion_ids.detach().clone()
        self._pending_motion_time = self._env._get_motion_times().detach().clone()
        self._pending_motion_offset = self._env._motion_time_offsets.detach().clone()
        self._pending_episode_step = self._env._timestep_buf.detach().clone()
        with torch.no_grad():
            phys_action = self._rep.map_action(
                action_clean, self._pending_motion_id, self._pending_motion_time, self._env
            )
        self._pending_phys_action = phys_action
        if self._pending_finite.any():
            self._iter_states.append(state_clean[self._pending_finite])
            self._iter_actions.append(phys_action[self._pending_finite])

    def _step_env(self, action):
        obs, r, done, info = super()._step_env(action)
        bad = ~self._is_sane(obs, 200.0)
        if bad.any():
            done[bad] = base_env.DoneFlags.FAIL.value
            obs = torch.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0).clamp(-200.0, 200.0)
            r = torch.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
        return obs, r, done, info

    def _record_data_post_step(self, next_obs, reward, done, next_info) -> None:
        next_finite = self._is_sane(next_obs, 200.0)
        disc_sane = self._is_sane(next_info["disc_obs"], 200.0)
        bad_env = ~(self._pending_finite & next_finite & disc_sane)
        if bad_env.any():
            self._iter_bad_env_count += int(bad_env.sum().item())
            done[bad_env] = base_env.DoneFlags.FAIL.value
            next_obs = torch.nan_to_num(next_obs, nan=0.0, posinf=0.0, neginf=0.0).clamp(-200.0, 200.0)
            reward = torch.nan_to_num(reward, nan=0.0, posinf=0.0, neginf=0.0)

        super()._record_data_post_step(next_obs, reward, done, next_info)
        is_done = (done != base_env.DoneFlags.NULL.value) | bad_env
        self._traj_buffer.add(
            state=self._pending_state,
            action=self._pending_phys_action,
            prev_action=self._prev_env_action,
            done=is_done,
            motion_id=self._pending_motion_id,
            motion_time=self._pending_motion_time,
            motion_offset=self._pending_motion_offset,
            episode_step=self._pending_episode_step,
        )
        self._prev_env_action = torch.where(
            is_done.unsqueeze(-1),
            torch.zeros_like(self._pending_action),
            self._pending_action,
        )
        d_obs = torch.nan_to_num(next_info["disc_obs"], nan=0.0, posinf=0.0, neginf=0.0).clamp(-200.0, 200.0)
        d_demo = torch.nan_to_num(next_info["disc_obs_demo"], nan=0.0, posinf=0.0, neginf=0.0).clamp(-200.0, 200.0)
        self._exp_buffer.record("disc_obs", d_obs)
        self._exp_buffer.record("disc_obs_demo", d_demo)
        self._exp_buffer.record("disc_valid", (~bad_env).float())

        # For dynamic rigid-body tasks (e.g. CarryEnv), record full post-step residuals directly
        # so discriminator & BPTT share exact box velocity channels (OV, OW).
        if self._rep.scene_object.tracks_canonical_body and (~is_done).any():
            with torch.no_grad():
                alive = ~is_done
                st = self._rep.pack_from_env(self._env)[alive]
                mids = self._env._motion_ids[alive]
                mt = self._env._get_motion_times()[alive]
                mlib = getattr(self._env, "_motion_lib", None)
                if mlib is not None:
                    r_rp, r_rr, r_rv, r_rw, r_jr, r_dv = mlib.calc_motion_frame(mids, mt)
                else:
                    ref = self._env._reference
                    fr = ref.frame_at(mt)
                    r_rp, r_rr = ref.root_pos[fr], ref.root_rot[fr]
                    r_rv, r_rw = ref.root_vel[fr], ref.root_ang_vel[fr]
                    r_jr, r_dv = ref.joint_rot[fr], ref.dof_vel[fr]
                r_bp, r_br = self._rep.forward_kinematics(r_rp, r_rr, r_jr)
                rp, rr, _, _, jr, _ = self._rep.unpack(st)
                bp, br = self._rep.forward_kinematics(rp, rr, jr)
                ref_obj = self._rep.scene_object.ref_state_at(mt, self._env)
                delta = self._rep.canonical_signed_residual_from_fk(
                    state=st, body_pos=bp, body_rot=br,
                    ref_root_pos=r_rp, ref_root_rot=r_rr, ref_root_vel=r_rv,
                    ref_root_avel=r_rw, ref_dof_vel=r_dv,
                    ref_body_pos=r_bp, ref_body_rot=r_br,
                    ref_obj_state=ref_obj, env=self._env,
                )
                self._iter_obj_deltas.append(delta)

    # ------------------------------------------------------------------
    # Normalizer Sync, Discriminator Reward Scoring & ReturnSampler Update
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _pair_error_metrics_chunked(
        self, policy: torch.Tensor, reference: torch.Tensor, chunk: int = 8192
    ) -> torch.Tensor:
        if policy.shape[0] == 0:
            return policy.new_zeros((0, self._model._pair_metrics.feature_dim))
        return torch.cat(
            [self._model.pair_to_error_metrics(p, r) for p, r in zip(policy.split(chunk), reference.split(chunk))],
            dim=0,
        )

    @torch.no_grad()
    def _pair_canonical_residual_chunked(
        self, policy: torch.Tensor, reference: torch.Tensor, chunk: int = 8192
    ) -> torch.Tensor:
        if policy.shape[0] == 0:
            return policy.new_zeros((0, self._rep.canonical_residual_dim))
        return torch.cat(
            [
                self._rep.disc_obs_pair_to_canonical_residual(p, r, env=self._env)
                for p, r in zip(policy.split(chunk), reference.split(chunk))
            ],
            dim=0,
        )

    def _score_disc_reward(self, canonical_residuals: torch.Tensor) -> torch.Tensor:
        """Score physical rollouts with the same energy mapping as imagined ones."""
        return self._model.eval_reward(canonical_residuals, self._rep.dt)

    @torch.no_grad()
    def calc_disc_reward_from_obs(self, policy: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        """Evaluate MIRA Even-ICNN (or Gaussian baseline) reward on raw paired ADD observations."""
        if policy.shape[0] == 0:
            return policy.new_zeros((0,))
        if self._reward_mode == "gaussian":
            metrics = self._pair_error_metrics_chunked(policy, reference)
            return compute_gaussian_tracking_reward_from_metrics(metrics, self._rep.dt)
        residuals = self._pair_canonical_residual_chunked(policy, reference)
        return self._score_disc_reward(residuals)

    @torch.no_grad()
    def _update_return_sampler(self) -> Dict[str, torch.Tensor]:
        all_obs = self._exp_buffer.get_data("disc_obs")
        all_demo = self._exp_buffer.get_data("disc_obs_demo")
        all_phase = self._exp_buffer.get_data("diag_phase")
        all_done = self._exp_buffer.get_data("done")
        T_len, E_len = all_phase.shape

        flat_obs = all_obs.reshape(-1, all_obs.shape[-1])
        flat_demo = all_demo.reshape(-1, all_demo.shape[-1])
        if self._reward_mode == "gaussian":
            flat_m = self._pair_error_metrics_chunked(flat_obs, flat_demo)
            flat_m = torch.nan_to_num(flat_m, nan=10.0, posinf=10.0, neginf=0.0).clamp(0.0, 100.0)
            step_r = compute_gaussian_tracking_reward_from_metrics(flat_m, self._rep.dt).reshape(T_len, E_len)
        else:
            flat_res = self._pair_canonical_residual_chunked(flat_obs, flat_demo)
            flat_res = torch.nan_to_num(flat_res, nan=50.0, posinf=50.0, neginf=-50.0).clamp(-50.0, 50.0)
            step_r = self._score_disc_reward(flat_res).reshape(T_len, E_len)

        v_max_curr = self._max_step_reward() / max(1.0 - float(self._discount), 1e-4)
        for t in range(T_len):
            d_t = all_done[t]
            term_t = d_t == base_env.DoneFlags.FAIL.value
            trunc_t = (d_t == base_env.DoneFlags.TIME.value) | (d_t == base_env.DoneFlags.SUCC.value)
            self._return_sampler.record(all_phase[t], step_r[t], term_t, trunc_t, v_max=v_max_curr)

        return {
            "rs_max_bin_prob": self._return_sampler.probs.max(),
            "rs_min_bin_val": self._return_sampler.value.min(),
        }

    def _build_train_data(self) -> Dict[str, torch.Tensor]:
        if self._need_normalizer_update():
            self._obs_norm.update()
        if self._iter_states:
            self._dynamics.update_normalization(
                torch.cat(self._iter_states, dim=0),
                torch.cat(self._iter_actions, dim=0),
            )

        disc_obs = self._exp_buffer.get_data_flat("disc_obs")
        disc_obs_demo = self._exp_buffer.get_data_flat("disc_obs_demo")
        disc_valid = self._exp_buffer.get_data_flat("disc_valid") > 0.5
        if disc_valid.any():
            disc_obs_v, disc_obs_demo_v = disc_obs[disc_valid], disc_obs_demo[disc_valid]
        else:
            disc_obs_v, disc_obs_demo_v = disc_obs, disc_obs_demo

        info: Dict[str, torch.Tensor] = {}
        with torch.no_grad():
            disc_ready = self._reward_mode == "gaussian" or bool(self._model._disc.initialized.item())
            if self._reward_mode == "gaussian":
                metrics = self._pair_error_metrics_chunked(disc_obs_v, disc_obs_demo_v)
                metrics = metrics[self._is_sane(metrics, 100.0)]
                step_r = compute_gaussian_tracking_reward_from_metrics(metrics, self._rep.dt)
            else:
                residuals = self._pair_canonical_residual_chunked(disc_obs_v, disc_obs_demo_v)
                residuals = residuals[self._is_sane(residuals, 50.0)]
                step_r = self._score_disc_reward(residuals)
            info["disc_reward_mean"] = step_r.mean()
            info["disc_reward_std"] = step_r.std()
            info["bad_physx_frames"] = torch.tensor(float(self._iter_bad_env_count), device=self._device)
            if self._exp_buffer.has_buffer("diag_phase"):
                if disc_ready:
                    info.update(self._update_return_sampler())
                else:
                    info["rs_max_bin_prob"] = self._return_sampler.probs.max()
                    info["rs_min_bin_val"] = self._return_sampler.value.min()
        return info

    def _update_normalizers(self) -> None:
        return

    # ------------------------------------------------------------------
    # Stage 1: Quadrature-Defect Lie World Model + Inertial-Normalized NRMSE
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _compute_inertial_rollout(self, s0: torch.Tensor, horizon_steps: int) -> torch.Tensor:
        """Zero-impulse ballistic rollout via the exact same Lie-GenCoord integrator."""
        curr = s0
        zero_pred = s0.new_zeros((s0.shape[0], self._rep.prediction_dim))
        preds: List[torch.Tensor] = []
        for _ in range(horizon_steps):
            curr = self._rep.apply_prediction(curr, zero_pred)
            preds.append(curr)
        return torch.stack(preds, dim=1)

    def _compute_wm_loss(
        self,
        pred_states: torch.Tensor,
        gt_states: torch.Tensor,
        s0: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        pred_blocks = self._rep.bryson_loss_blocks(pred_states)
        gt_blocks = self._rep.bryson_loss_blocks(gt_states)

        if self._reward_mode == "gaussian":
            total_weighted = pred_states.new_zeros(())
            total_width = 0.0
            metrics: Dict[str, torch.Tensor] = {}
            for name, weight in self._bryson_weights.items():
                sq = (pred_blocks[name] - gt_blocks[name]).square()
                mse = sq.mean()
                width = float(sq.shape[-1])
                total_weighted = total_weighted + mse * weight * width
                total_width += width
                metrics[f"wm_rmse_{name}"] = torch.sqrt(mse.detach() + 1e-12)
            return total_weighted / total_width, metrics

        # Zero-Bryson Inertial-Normalized Relative Dynamics NRMSE on the minimal
        # robot state tangent manifold T_s Q:
        #   L_WM(phi) = (1 / sum_k d_k) * sum_k d_k * RMSE(x_hat_k, x_k) / RMSE(x_inert_k, x_k).
        if s0 is None:
            s0 = gt_states[:, 0]
        inert_states = self._compute_inertial_rollout(s0, pred_states.shape[1])
        inert_blocks = self._rep.bryson_loss_blocks(inert_states)

        dof_dim = float(pred_blocks["dof_vel"].shape[-1])
        manifold_dims = {
            "root_pos": 3.0,
            "root_ori": 3.0,
            "joint_ori": dof_dim,
            "root_vel": 3.0,
            "root_avel": 3.0,
            "dof_vel": dof_dim,
        }
        obj_floor_key = {
            "obj_pos": "root_pos",
            "obj_ori": "root_ori",
            "obj_vel": "root_vel",
            "obj_avel": "root_avel",
        }
        inert_rms = {
            name: torch.sqrt(
                (inert_blocks[name] - gt_blocks[name]).square().mean().detach() + 1e-6
            )
            for name in self._bryson_weights
        }
        weighted_nrmse = pred_states.new_zeros(())
        total_dof = 0.0
        metrics = {}
        bryson_weighted = pred_states.new_zeros(())
        total_width = 0.0
        for name, weight in self._bryson_weights.items():
            sq = (pred_blocks[name] - gt_blocks[name]).square()
            mse = sq.mean()
            rmse = torch.sqrt(mse + 1e-8)
            rmse_in = inert_rms[name]
            floor_name = obj_floor_key.get(name)
            if floor_name is not None and floor_name in inert_rms:
                rmse_in = torch.maximum(rmse_in, inert_rms[floor_name])
            d_k = manifold_dims.get(name, 3.0 if "ori" in name else float(sq.shape[-1]))
            weighted_nrmse = weighted_nrmse + d_k * (rmse / rmse_in)
            total_dof += d_k
            with torch.no_grad():
                width = float(sq.shape[-1])
                bryson_weighted = bryson_weighted + mse.detach() * weight * width
                total_width += width
                metrics[f"wm_rmse_{name}"] = torch.sqrt(mse.detach() + 1e-12)

        with torch.no_grad():
            metrics["wm_bryson_ref"] = bryson_weighted / max(total_width, 1.0)
        return weighted_nrmse / max(total_dof, 1.0), metrics

    def _update_wm(self, num_batches: int) -> Dict[str, torch.Tensor]:
        self._dynamics.train()
        for p in self._model.get_wm_params():
            p.requires_grad_(True)

        totals: Dict[str, torch.Tensor] = {}
        done_batches = 0
        for _ in range(num_batches):
            sample = self._traj_buffer.sample_sequences(self._wm_horizon, self._wm_batch_size)
            if sample is None:
                break
            states_seq, actions_seq = sample
            curr = states_seq[:, 0]
            preds: List[torch.Tensor] = []
            for k in range(self._wm_horizon - 1):
                curr = self._dynamics(curr, actions_seq[:, k])
                preds.append(curr)
            pred_seq = torch.stack(preds, dim=1)
            gt_seq = states_seq[:, 1:]
            loss, metrics = self._compute_wm_loss(pred_seq, gt_seq, s0=states_seq[:, 0])

            self._wm_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(self._model.get_wm_params(), max_norm=1.0)
            if torch.isfinite(loss) and torch.isfinite(grad_norm):
                self._wm_optimizer.step()
            else:
                self._wm_optimizer.zero_grad(set_to_none=True)

            step_info = {"wm_loss": loss.detach(), "wm_grad_norm": grad_norm.detach(), **metrics}
            for k, v in step_info.items():
                totals[k] = totals[k] + v if k in totals else v
            done_batches += 1

        if done_batches == 0:
            return {}
        return {k: v / float(done_batches) for k, v in totals.items()}

    # ------------------------------------------------------------------
    # Stage 2: Zero-Bias Minimax discriminator update
    # ------------------------------------------------------------------

    def _update_disc(self) -> Dict[str, torch.Tensor]:
        """Update the zero-bias monotone 1-Lipschitz minimax discriminator."""
        if self._reward_mode == "gaussian":
            return {}

        disc = self._model._disc
        with torch.no_grad():
            if self._rep.scene_object.tracks_canonical_body and getattr(self, "_iter_obj_deltas", None):
                delta_cur = torch.cat(self._iter_obj_deltas, dim=0)
            else:
                disc_obs = self._exp_buffer.get_data_flat("disc_obs")
                disc_obs_demo = self._exp_buffer.get_data_flat("disc_obs_demo")
                disc_valid = self._exp_buffer.get_data_flat("disc_valid") > 0.5
                if disc_valid.any():
                    disc_obs_v, disc_obs_demo_v = disc_obs[disc_valid], disc_obs_demo[disc_valid]
                else:
                    disc_obs_v, disc_obs_demo_v = disc_obs, disc_obs_demo
                delta_cur = self._pair_canonical_residual_chunked(disc_obs_v, disc_obs_demo_v)

            delta_cur = delta_cur[self._is_sane(delta_cur, 50.0)]
            if delta_cur.shape[0] > 0:
                self._disc_fake_buf.add(delta_cur)
                disc.update_scale_from_residuals(delta_cur, self._rep.physical_error_groups)

        if self._disc_fake_buf.size < 64 or delta_cur.shape[0] < 32:
            return {}

        disc_params = self._model.get_disc_params()
        disc.train()
        for p in disc_params:
            p.requires_grad_(True)

        n_steps = (
            self._disc_warmup_steps
            if not bool(disc.initialized.item())
            else self._disc_updates_per_iter
        )
        batch_size = self._disc_batch_size
        cur_half = batch_size // 2
        rep_half = batch_size - cur_half

        last_metrics: Dict[str, torch.Tensor] = {}
        try:
            for _ in range(n_steps):
                cur_idx = torch.randint(delta_cur.shape[0], (cur_half,), device=self._device)
                xf_raw = torch.cat((delta_cur[cur_idx], self._disc_fake_buf.sample(rep_half)), dim=0)

                loss, step_m = disc.compute_minimax_loss(xf_raw)
                self._disc_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(disc_params, max_norm=5.0)
                if torch.isfinite(loss) and torch.isfinite(gn):
                    self._disc_optimizer.step()
                else:
                    self._disc_optimizer.zero_grad(set_to_none=True)
                last_metrics = step_m
            disc.initialized.fill_(True)
        finally:
            disc.eval()
            for p in disc_params:
                p.requires_grad_(False)

        return last_metrics

    # ------------------------------------------------------------------
    # Stage 3: Differentiable Imagined BPTT + GAE Critic Update
    # ------------------------------------------------------------------

    def _max_step_reward(self) -> float:
        if self._reward_mode == "gaussian":
            return float(5.0 * self._rep.dt)
        return self._model._disc.max_step_reward(self._rep.dt)

    def _compute_imagined_mira_reward(
        self,
        next_state: torch.Tensor,
        next_body_pos: torch.Tensor,
        next_body_rot: torch.Tensor,
        ref: Dict[str, torch.Tensor],
        t: int,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self._reward_mode == "gaussian":
            reward = compute_gaussian_tracking_reward(
                rep=self._rep,
                state=next_state,
                body_pos=next_body_pos,
                body_rot=next_body_rot,
                ref_root_pos=ref["ref_root_pos"][t],
                ref_root_rot=ref["ref_root_rot"][t],
                ref_root_vel=ref["ref_root_vel"][t],
                ref_root_avel=ref["ref_root_avel"][t],
                ref_dof_vel=ref["ref_dof_vel"][t],
                ref_body_pos=ref["ref_body_pos"][t],
                ref_body_rot=ref["ref_body_rot"][t],
                dt=self._rep.dt,
            )
            return reward, None
        ref_obj = ref["ref_obj_state"][t] if "ref_obj_state" in ref else None
        xi = self._rep.canonical_signed_residual_from_fk(
            state=next_state,
            body_pos=next_body_pos,
            body_rot=next_body_rot,
            ref_root_pos=ref["ref_root_pos"][t],
            ref_root_rot=ref["ref_root_rot"][t],
            ref_root_vel=ref["ref_root_vel"][t],
            ref_root_avel=ref["ref_root_avel"][t],
            ref_dof_vel=ref["ref_dof_vel"][t],
            ref_body_pos=ref["ref_body_pos"][t],
            ref_body_rot=ref["ref_body_rot"][t],
            ref_obj_state=ref_obj,
            env=self._env,
        )
        energy = self._model.eval_disc_energy(xi).squeeze(-1)
        reward = self._model._disc.energy_to_reward(energy, self._rep.dt)
        return reward, energy

    def _fit_critic_gae(
        self,
        obs_stack: torch.Tensor,
        rew_stack: torch.Tensor,
        done_stack: torch.Tensor,
        last_norm_obs: torch.Tensor,
        gamma: float,
        v_max: float,
    ) -> torch.Tensor:
        H = obs_stack.shape[0]
        with torch.no_grad():
            vals = self._model.eval_critic(obs_stack.reshape(-1, obs_stack.shape[-1])).reshape(H, -1)
            last_v = self._model.eval_critic(last_norm_obs).squeeze(-1).clamp(max=v_max)
            targets = compute_gae_returns(
                vals, last_v, rew_stack, done_stack, gamma, self._td_lambda
            ).clamp(max=v_max)

        for p in self._model.get_critic_params():
            p.requires_grad_(True)
        self._model._critic_layers.train()
        self._model._critic_out.train()

        flat_obs = obs_stack.reshape(-1, obs_stack.shape[-1])
        flat_tar = targets.reshape(-1)
        n_total = (flat_tar.shape[0] // self._critic_minibatches) * self._critic_minibatches
        losses: List[torch.Tensor] = []
        for _ in range(self._critic_epochs):
            perm = torch.randperm(n_total, device=self._device).view(self._critic_minibatches, -1)
            for mb in perm:
                pred_v = self._model.eval_critic(flat_obs[mb]).squeeze(-1)
                c_loss = (flat_tar[mb] - pred_v).square().mean()
                self._critic_optimizer.zero_grad(set_to_none=True)
                c_loss.backward()
                c_gn = torch.nn.utils.clip_grad_norm_(self._model.get_critic_params(), max_norm=1.0)
                if torch.isfinite(c_loss) and torch.isfinite(c_gn):
                    self._critic_optimizer.step()
                else:
                    self._critic_optimizer.zero_grad(set_to_none=True)
                losses.append(c_loss.detach())
        return torch.stack(losses).mean()

    def _update_policy_bptt(self, num_batches: int) -> Dict[str, torch.Tensor]:
        if self._traj_buffer.size == 0:
            return {}

        # Freeze WM and discriminator weights while keeping input gradients flowing
        self._dynamics.eval()
        for p in self._model.get_wm_params():
            p.requires_grad_(False)
        self._model._disc.eval()
        for p in self._model.get_disc_params():
            p.requires_grad_(False)

        self._model._actor_layers.train()
        self._model._action_dist.train()

        H = self._policy_horizon
        gamma = float(self._discount)
        v_max = self._max_step_reward() / max(1.0 - gamma, 1e-4)
        pose_term_dist = float(getattr(self._env, "_pose_termination_dist", 1.0))

        totals: Dict[str, torch.Tensor] = {}
        try:
            for _ in range(num_batches):
                starts = self._traj_buffer.sample_starts(self._policy_batch_size)
                state = starts["state"].detach()
                motion_ids = starts["motion_id"]
                prev_norm_a = self._a_norm.normalize(starts["prev_action"].detach()).detach()
                ref = prefetch_reference_horizon(
                    self._env, self._rep, motion_ids, starts["motion_offset"], starts["episode_step"], H
                )
                rpos0, rrot0, _, _, jrot0, _ = self._rep.unpack(state)
                body_pos, _ = self._rep.forward_kinematics(rpos0, rrot0, jrot0)

                ret = torch.zeros(state.shape[0], device=self._device)
                bound_acc = torch.zeros(state.shape[0], device=self._device)
                rate_acc = torch.zeros(state.shape[0], device=self._device)
                survival = torch.ones(state.shape[0], device=self._device)
                reward_grad_norm_val = torch.zeros((), device=self._device)
                disc_energy_val = torch.zeros((), device=self._device)

                rollout_obs: List[torch.Tensor] = []
                rollout_rewards: List[torch.Tensor] = []
                rollout_dones: List[torch.Tensor] = []

                for t in range(H):
                    obs_time_t = ref["obs_motion_times"][t]
                    obs_t = self._rep.compute_actor_obs(
                        state=state,
                        body_pos=body_pos,
                        env=self._env,
                        tar_root_pos=ref["tar_root_pos"][t] if "tar_root_pos" in ref else None,
                        tar_root_rot=ref["tar_root_rot"][t] if "tar_root_rot" in ref else None,
                        tar_joint_rot=ref["tar_joint_rot"][t] if "tar_joint_rot" in ref else None,
                        tar_key_pos=ref["tar_key_pos"][t] if "tar_key_pos" in ref else None,
                        motion_phase=ref["obs_phase"][t] if "obs_phase" in ref else None,
                        motion_time=obs_time_t,
                    )
                    norm_obs_t = self._obs_norm.normalize(obs_t)

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=norm_obs_t.is_cuda):
                        norm_a_raw = self._model.eval_actor(norm_obs_t).mode.float()

                    norm_a_clamped = norm_a_raw.clamp(-1.0, 1.0)
                    action_t = self._a_norm.unnormalize(norm_a_clamped)
                    phys_action_t = self._rep.map_action(action_t, motion_ids, obs_time_t, self._env)
                    next_state = self._dynamics(state, phys_action_t)
                    nrpos, nrrot, _, _, njrot, _ = self._rep.unpack(next_state)
                    next_body_pos, next_body_rot = self._rep.forward_kinematics(nrpos, nrrot, njrot)

                    term_prob_t = compute_soft_termination(
                        root_pos=nrpos,
                        root_rot=nrrot,
                        body_pos=next_body_pos,
                        ref_root_pos=ref["ref_root_pos"][t],
                        ref_root_rot=ref["ref_root_rot"][t],
                        ref_body_pos=ref["ref_body_pos"][t],
                        pose_termination_dist=pose_term_dist,
                        termination_softness=self._termination_softness,
                    )
                    term_prob_t = torch.where(ref["clip_end"][t], torch.ones_like(term_prob_t), term_prob_t)

                    rollout_obs.append(norm_obs_t.detach())
                    rollout_dones.append(term_prob_t.detach())

                    discount_t = gamma ** t
                    reward_t, energy_t = self._compute_imagined_mira_reward(
                        next_state,
                        next_body_pos,
                        next_body_rot,
                        ref,
                        t,
                    )
                    rollout_rewards.append(reward_t.detach())
                    ret = ret + discount_t * survival * reward_t
                    if t == 0 and energy_t is not None:
                        disc_energy_val = energy_t.mean().detach()
                        reward_grad_norm_val = self._model._disc.energy_grad_scale(
                            energy_t.detach(), self._rep.dt
                        ).mean()

                    if self._action_bound_weight > 0.0:
                        viol = (
                            torch.clamp_max(norm_a_raw + 1.0, 0.0).square()
                            + torch.clamp_min(norm_a_raw - 1.0, 0.0).square()
                        ).sum(dim=-1)
                        bound_acc = bound_acc + discount_t * survival * (self._rep.dt * viol)

                    if self._action_rate_weight > 0.0:
                        rate_t = (norm_a_clamped - prev_norm_a).square().sum(dim=-1)
                        rate_acc = rate_acc + discount_t * survival * (self._rep.dt * rate_t)

                    if self._survival_masking:
                        survival = survival * (1.0 - term_prob_t)

                    state, body_pos, prev_norm_a = next_state, next_body_pos, norm_a_clamped

                rew_stack = torch.stack(rollout_rewards, dim=0)

                # Bootstrap value at t = H
                last_obs = self._rep.compute_actor_obs(
                    state=state,
                    body_pos=body_pos,
                    env=self._env,
                    tar_root_pos=ref["tar_root_pos"][H] if "tar_root_pos" in ref else None,
                    tar_root_rot=ref["tar_root_rot"][H] if "tar_root_rot" in ref else None,
                    tar_joint_rot=ref["tar_joint_rot"][H] if "tar_joint_rot" in ref else None,
                    tar_key_pos=ref["tar_key_pos"][H] if "tar_key_pos" in ref else None,
                    motion_phase=ref["obs_phase"][H] if "obs_phase" in ref else None,
                    motion_time=ref["obs_motion_times"][H],
                )
                last_norm_obs = self._obs_norm.normalize(last_obs)

                for p in self._model.get_critic_params():
                    p.requires_grad_(False)
                self._model._critic_layers.eval()
                self._model._critic_out.eval()
                last_val = self._model.eval_critic(last_norm_obs).squeeze(-1).clamp(max=v_max)
                alive = survival if self._survival_masking else (1.0 - term_prob_t)
                ret = ret + (gamma ** H) * alive * last_val

                actor_loss = (
                    -ret
                    + self._action_bound_weight * bound_acc
                    + self._action_rate_weight * rate_acc
                ).mean()
                self._actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                actor_params = self._model.get_actor_params()
                actor_grad_norm = torch.nn.utils.clip_grad_norm_(actor_params, max_norm=self._grad_clip_norm)
                if torch.isfinite(actor_loss) and torch.isfinite(actor_grad_norm):
                    if self._grad_clip_value > 0.0:
                        torch.nn.utils.clip_grad_value_(actor_params, self._grad_clip_value)
                    self._actor_optimizer.step()
                else:
                    self._actor_optimizer.zero_grad(set_to_none=True)

                critic_loss = self._fit_critic_gae(
                    torch.stack(rollout_obs, dim=0),
                    rew_stack,
                    torch.stack(rollout_dones, dim=0),
                    last_norm_obs.detach(),
                    gamma,
                    v_max,
                )
                step_info = {
                    "bptt_return": ret.mean().detach(),
                    "bptt_step_reward": rew_stack.mean().detach(),
                    "bptt_survival_end": survival.mean().detach(),
                    "bptt_actor_grad_norm": actor_grad_norm.detach(),
                    "bptt_bound_loss": bound_acc.mean().detach(),
                    "bptt_reward_input_grad_norm": reward_grad_norm_val,
                    "disc_energy_mean": disc_energy_val,
                    "critic_loss": critic_loss,
                }
                for k, v in step_info.items():
                    totals[k] = totals[k] + v if k in totals else v
        finally:
            for p in self._model.get_wm_params():
                p.requires_grad_(True)

        return {k: v / float(num_batches) for k, v in totals.items()}

    # ------------------------------------------------------------------
    # Main Update Loop & Checkpointing
    # ------------------------------------------------------------------

    def _update_lr_schedule(self) -> float:
        if self._lr_decay_iters <= 0 or self._lr_min_ratio >= 1.0:
            return 1.0
        prog = min(1.0, float(self._iter) / float(self._lr_decay_iters))
        mult = self._lr_min_ratio + 0.5 * (1.0 - self._lr_min_ratio) * (1.0 + math.cos(math.pi * prog))
        self._actor_optimizer.set_lr(self._policy_lr * mult)
        self._critic_optimizer.set_lr(self._critic_lr * mult)
        self._wm_optimizer.set_lr(self._wm_lr * mult)
        if self._reward_mode != "gaussian":
            for pg in self._disc_optimizer.param_groups:
                pg["lr"] = self._disc_lr * mult
        return mult

    def _update_model(self) -> Dict[str, torch.Tensor]:
        info: Dict[str, torch.Tensor] = {}
        info["lr_mult"] = torch.tensor(self._update_lr_schedule(), device=self._device)

        if not self._wm_warmed_up and self._traj_buffer.size >= self._wm_horizon:
            info.update(self._update_wm(self._wm_warmup_batches))
            self._wm_warmed_up = True

        if self._traj_buffer.size >= self._wm_horizon:
            cycle_totals: Dict[str, torch.Tensor] = {}
            for cycle in range(self._updates_per_iter):
                wm_info = self._update_wm(self._wm_batches_per_cycle)
                if cycle == 0 and self._reward_mode != "gaussian":
                    info.update(self._update_disc())
                pol_info = self._update_policy_bptt(self._policy_batches_per_cycle)
                for d in (wm_info, pol_info):
                    for k, v in d.items():
                        cycle_totals[k] = cycle_totals[k] + v if k in cycle_totals else v
            for k, v in cycle_totals.items():
                info[k] = v / float(self._updates_per_iter)

        if torch.cuda.is_available() and torch.device(self._device).type == "cuda":
            if torch.cuda.memory_reserved(self._device) > 5 * 1024 * 1024 * 1024:
                torch.cuda.empty_cache()
        return info

    def _get_checkpoint_extra_state(self) -> dict:
        state = super()._get_checkpoint_extra_state()
        state["mira_wm"] = {
            "monotone_schema_version": MONOTONE_SCHEMA_VERSION,
            "canonical_residual_dim": self._model._disc.in_dim,
            "wm_warmed_up": self._wm_warmed_up,
            "return_sampler": self._return_sampler.state_dict(),
        }
        return state

    def _load_checkpoint_extra_state(self, state: dict) -> None:
        mira_state = state.get("mira_wm")
        if mira_state is not None:
            self._wm_warmed_up = bool(mira_state.get("wm_warmed_up", False))
            if "return_sampler" in mira_state:
                self._return_sampler.load_state_dict(mira_state["return_sampler"])
        super()._load_checkpoint_extra_state(state)

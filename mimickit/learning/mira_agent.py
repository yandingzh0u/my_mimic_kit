"""Unified MIRA Agent: Monotone 1-Lipschitz Imitation + Differentiable World-Model BPTT.

Welds MIRA's componentwise monotone 1-Lipschitz physical-error discriminator
with SuperMimic's differentiable Lie-GenCoord world model, imagined BPTT,
``[2048, 1024, 512, 256]`` LayerNorm+GELU policy, Muon optimizer, and
adaptive hard-phase ReturnSampler.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

import envs.base_env as base_env
import learning.base_agent as base_agent
import learning.experience_buffer as experience_buffer
from learning.mira import (
    CircularTrajectoryBuffer,
    HybridMuonAdam,
    LieGenCoordRepresentation,
    PhaseReturnSampler,
    PhysicalErrorNormalizer,
    aggregate_physical_groups,
    compute_gae_returns,
    compute_gaussian_tracking_reward,
    compute_gaussian_tracking_reward_from_metrics,
    compute_soft_termination,
    physical_feature_slices,
    prefetch_reference_horizon,
    softplus_disc_reward,
)
from learning.mira_model import HIDDEN_WIDTHS, MIRAModel, MONOTONE_SCHEMA_VERSION
import util.torch_util as torch_util


class MIRAAgent(base_agent.BaseAgent):
    """MIRA agent powered by differentiable world-model BPTT, Muon, and ReturnSampler."""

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

        # Reward mode: "mira" (default monotone 1-Lipschitz discriminator) or
        # "gaussian" (SuperMimic handcrafted Gaussian-kernel baseline on same WM)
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

        self._bryson_weights = {
            "root_pos": 1.0 / (float(config.get("nominal_error_root_pos", 0.01)) ** 2),
            "root_ori": 1.0 / (float(config.get("nominal_error_root_ori", 0.02)) ** 2),
            "joint_ori": 1.0 / (float(config.get("nominal_error_joint_ori", 0.1)) ** 2),
            "root_vel": 1.0 / (float(config.get("nominal_error_root_vel", 0.25)) ** 2),
            "root_avel": 1.0 / (float(config.get("nominal_error_root_avel", 0.75)) ** 2),
            "dof_vel": 1.0 / (float(config.get("nominal_error_dof_vel", 1.5)) ** 2),
        }

        # Differentiable BPTT actor-critic parameters (Muon + cosine LR welded)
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
        self._action_bound_weight = float(config.get("action_bound_weight", 5.0))
        self._action_rate_weight = float(config.get("action_rate_weight", 0.05))
        self._collect_action_noise = float(config.get("collect_action_noise", 0.02))
        self._critic_epochs = int(config.get("critic_epochs", 5))
        self._critic_minibatches = int(config.get("critic_minibatches", 4))

        # Monotone MIRA reward shaping for BPTT (strictly monotone & 1-Lipschitz)
        self._bptt_reward_scale = float(config.get("bptt_reward_scale", 0.12))
        self._bptt_reward_margin = float(config.get("bptt_reward_margin", 3.0))

        # SuperMimic ReturnSampler (adaptive hard-phase RSI, always enabled)
        self._rs_bins = int(config.get("return_sampler_bins", 20))
        self._rs_steepness = float(config.get("return_sampler_steepness", 15.0))
        self._rs_explore = float(config.get("return_sampler_explore", 0.4))
        self._rs_keep = float(config.get("return_sampler_keep", 0.1))
        self._rs_memory = int(config.get("return_sampler_memory", 256))

        # MIRA monotone 1-Lipschitz discriminator parameters
        if float(config.get("disc_grad_penalty", 0.0)) != 0.0:
            raise ValueError("MIRA requires disc_grad_penalty=0 (1-Lipschitz is enforced structurally)")
        self._disc_lr = float(config.get("disc_lr", 2.5e-4))
        self._disc_weight_decay = float(config.get("disc_weight_decay", 1e-4))
        self._disc_optimizer_type = str(config.get("disc_optimizer_type", "SGD")).upper()
        self._disc_buffer_size = int(config.get("disc_buffer_size", 200000))
        self._disc_replay_samples = int(config.get("disc_replay_samples", 1000))
        self._disc_batch_size = int(config.get("disc_batch_size", 4096))
        self._disc_updates_per_iter = int(config.get("disc_updates_per_iter", 8))
        self._disc_logit_reg = float(config.get("disc_logit_reg", 0.01))
        self._disc_group_size_scaling = bool(config.get("disc_group_size_scaling", True))

        self._wm_warmed_up = False

    def _build_normalizers(self) -> None:
        super()._build_normalizers()
        dtype = torch_util.numpy_dtype_to_torch(self._env.get_disc_obs_space().dtype)
        self._disc_obs_norm = PhysicalErrorNormalizer(
            device=self._device,
            dtype=dtype,
            feature_slices=physical_feature_slices(self._env),
            group_size_scaling=self._disc_group_size_scaling,
        )

    def _build_model(self, config: dict) -> None:
        rep = LieGenCoordRepresentation(
            env=self._env,
            decimation=self._decimation,
            include_root_xy=self._include_root_xy,
            spherical_right_mul=self._spherical_right_mul,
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
        self._pos_diff = torch.zeros(self._model._pair_metrics.feature_dim, device=self._device)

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
        disc_params = [p for p in self._model.get_disc_params() if p.requires_grad]
        if self._disc_optimizer_type == "ADAM":
            self._disc_optimizer = torch.optim.Adam(
                disc_params, lr=self._disc_lr, weight_decay=self._disc_weight_decay
            )
        else:
            self._disc_optimizer = torch.optim.SGD(
                disc_params, lr=self._disc_lr, momentum=0.9,
                weight_decay=self._disc_weight_decay,
            )

    def _get_optimizers(self) -> dict:
        return {
            "actor": self._actor_optimizer,
            "critic": self._critic_optimizer,
            "wm": self._wm_optimizer,
            "disc": self._disc_optimizer,
        }

    def _sync_optimizer(self) -> None:
        return

    def _get_exp_buffer_length(self) -> int:
        return self._steps_per_iter

    def _build_exp_buffer(self, config: dict) -> None:
        super()._build_exp_buffer(config)
        num_envs = self.get_num_envs()
        action_dim = int(self.get_action_size())
        self._traj_buffer = CircularTrajectoryBuffer(
            num_envs=num_envs,
            capacity=self._traj_buffer_size,
            state_dim=self._rep.full_state_dim,
            action_dim=action_dim,
            device=torch.device(self._device),
        )
        self._prev_env_action = torch.zeros((num_envs, action_dim), device=self._device)
        self._disc_buffer = experience_buffer.ExperienceBuffer(
            buffer_length=self._disc_buffer_size,
            batch_size=1,
            device=self._device,
        )
        self._return_sampler = PhaseReturnSampler(
            num_envs=num_envs,
            bin_count=self._rs_bins,
            horizon=self._steps_per_iter,
            gamma=float(self._discount),
            memory=self._rs_memory,
            steepness=self._rs_steepness,
            explore=self._rs_explore,
            keep=self._rs_keep,
            v_max=max(self._max_step_reward() / max(1.0 - float(self._discount), 1e-4), 1.0),
            device=torch.device(self._device),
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

    # ------------------------------------------------------------------
    # Normalizer Sync, Replay Push & ReturnSampler Update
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
    def calc_disc_reward_from_obs(self, policy: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        """Evaluate MIRA monotone reward on raw paired ADD observations (used by evaluators)."""
        metrics = self._pair_error_metrics_chunked(policy, reference)
        if metrics.shape[0] == 0:
            return metrics.new_zeros((0,))
        if self._reward_mode == "gaussian":
            return compute_gaussian_tracking_reward_from_metrics(metrics, self._rep.dt)
        logits = self._model.eval_disc(self._disc_obs_norm.normalize(metrics)).squeeze(-1)
        return self._bptt_reward_scale * softplus_disc_reward(logits, margin=self._bptt_reward_margin)

    @torch.no_grad()
    def _update_return_sampler(self) -> Dict[str, torch.Tensor]:
        all_obs = self._exp_buffer.get_data("disc_obs")
        all_demo = self._exp_buffer.get_data("disc_obs_demo")
        all_phase = self._exp_buffer.get_data("diag_phase")
        all_done = self._exp_buffer.get_data("done")
        T_len, E_len = all_phase.shape

        flat_m = self._pair_error_metrics_chunked(
            all_obs.reshape(-1, all_obs.shape[-1]),
            all_demo.reshape(-1, all_demo.shape[-1]),
        )
        flat_m = torch.nan_to_num(flat_m, nan=10.0, posinf=10.0, neginf=0.0).clamp(0.0, 100.0)
        if self._reward_mode == "gaussian":
            step_r = compute_gaussian_tracking_reward_from_metrics(flat_m, self._rep.dt).reshape(T_len, E_len)
        else:
            flat_l = self._model.eval_disc(self._disc_obs_norm.normalize(flat_m)).squeeze(-1)
            step_r = (
                self._bptt_reward_scale * softplus_disc_reward(flat_l, margin=self._bptt_reward_margin)
            ).reshape(T_len, E_len)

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

        n = disc_obs_v.shape[0]
        num_push = min(
            n,
            self._disc_replay_samples if self._disc_buffer.is_full()
            else self._disc_buffer.get_capacity(),
        )
        idx = torch.randperm(n, device=self._device)[:num_push]
        self._disc_buffer.push({
            "disc_obs": disc_obs_v[idx].unsqueeze(1),
            "disc_obs_demo": disc_obs_demo_v[idx].unsqueeze(1),
        })

        info: Dict[str, torch.Tensor] = {}
        with torch.no_grad():
            metrics = self._pair_error_metrics_chunked(disc_obs_v, disc_obs_demo_v)
            metrics = metrics[self._is_sane(metrics, 100.0)]
            if self._reward_mode == "gaussian":
                disc_r = compute_gaussian_tracking_reward_from_metrics(metrics, self._rep.dt)
            else:
                if self._need_normalizer_update() and metrics.shape[0] > 0:
                    self._disc_obs_norm.record(metrics)
                    self._disc_obs_norm.update()
                logits = self._model.eval_disc(self._disc_obs_norm.normalize(metrics)).squeeze(-1)
                disc_r = softplus_disc_reward(logits, margin=self._bptt_reward_margin)
            info["disc_reward_mean"] = disc_r.mean()
            info["disc_reward_std"] = disc_r.std()
            info["bad_physx_frames"] = torch.tensor(float(self._iter_bad_env_count), device=self._device)
            if self._exp_buffer.has_buffer("diag_phase"):
                info.update(self._update_return_sampler())
        return info

    def _update_normalizers(self) -> None:
        return

    # ------------------------------------------------------------------
    # Stage 1: MIRA Monotone 1-Lipschitz Discriminator Update
    # ------------------------------------------------------------------

    def _update_disc(self) -> Dict[str, torch.Tensor]:
        self._model._disc_energy.train()
        for p in self._model.get_disc_params():
            p.requires_grad_(True)

        totals: Dict[str, torch.Tensor] = {}
        steps = max(1, self._disc_updates_per_iter)
        for _ in range(steps):
            batch = self._exp_buffer.sample(self._disc_batch_size)
            replay = self._disc_buffer.sample(batch["disc_obs"].shape[0])
            policy = torch.cat((batch["disc_obs"], replay["disc_obs"]), dim=0)
            reference = torch.cat((batch["disc_obs_demo"], replay["disc_obs_demo"]), dim=0)

            with torch.no_grad():
                metrics = self._pair_error_metrics_chunked(policy, reference)
                sane = self._is_sane(metrics, 100.0)
                if sane.any():
                    metrics = metrics[sane]
                normalized = self._disc_obs_norm.normalize(metrics)

            scores = self._model.eval_disc(
                torch.cat((self._pos_diff.unsqueeze(0), normalized), dim=0)
            ).squeeze(-1)
            pos_logit, neg_logit = scores[:1], scores[1:]
            cls_loss = 0.5 * (
                F.binary_cross_entropy_with_logits(pos_logit, torch.ones_like(pos_logit))
                + F.binary_cross_entropy_with_logits(neg_logit, torch.zeros_like(neg_logit))
            )
            logit_reg = self._disc_logit_reg * self._model.get_disc_logit_weights().square().sum()
            loss = cls_loss + logit_reg

            self._disc_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            disc_gn = torch.nn.utils.clip_grad_norm_(self._model.get_disc_params(), max_norm=1.0)
            if torch.isfinite(loss) and torch.isfinite(disc_gn):
                self._disc_optimizer.step()
            else:
                self._disc_optimizer.zero_grad(set_to_none=True)

            step_info = {
                "disc_loss": loss.detach(),
                "disc_cls_loss": cls_loss.detach(),
                "disc_pos_logit": pos_logit.mean().detach(),
                "disc_neg_logit": neg_logit.mean().detach(),
                "disc_pos_acc": (pos_logit > 0).float().mean().detach(),
                "disc_neg_acc": (neg_logit < 0).float().mean().detach(),
            }
            for k, v in step_info.items():
                totals[k] = totals[k] + v if k in totals else v

        return {k: v / float(steps) for k, v in totals.items()}

    # ------------------------------------------------------------------
    # Stage 2: Differentiable World Model Supervised Update (Bryson's Rule)
    # ------------------------------------------------------------------

    def _compute_wm_loss(
        self, pred_states: torch.Tensor, gt_states: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        pred_blocks = self._rep.bryson_loss_blocks(pred_states)
        gt_blocks = self._rep.bryson_loss_blocks(gt_states)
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
            loss, metrics = self._compute_wm_loss(torch.stack(preds, dim=1), states_seq[:, 1:])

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
    # Stage 3: Differentiable Imagined BPTT + GAE Critic Update
    # ------------------------------------------------------------------

    def _max_step_reward(self) -> float:
        if self._reward_mode == "gaussian":
            return float(5.0 * self._rep.dt)
        return float(
            self._bptt_reward_scale
            * softplus_disc_reward(
                self._model._anchor_logit.detach(), margin=self._bptt_reward_margin
            ).item()
        )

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
        z = self._rep.compute_mira_error_metrics(
            state=next_state,
            body_pos=next_body_pos,
            body_rot=next_body_rot,
            ref_root_pos=ref["ref_root_pos"][t],
            ref_root_vel=ref["ref_root_vel"][t],
            ref_root_avel=ref["ref_root_avel"][t],
            ref_dof_vel=ref["ref_dof_vel"][t],
            ref_body_pos=ref["ref_body_pos"][t],
            ref_body_rot=ref["ref_body_rot"][t],
            motion_time=ref["ref_motion_times"][t],
            env=self._env,
        )
        z_norm = self._disc_obs_norm.normalize(z)
        logits = self._model.eval_disc(z_norm).squeeze(-1)
        reward = self._bptt_reward_scale * softplus_disc_reward(
            logits, margin=self._bptt_reward_margin
        )
        return reward, z_norm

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

        # Freeze WM & MIRA discriminator weights while keeping input gradients flowing
        self._dynamics.eval()
        self._model._disc_energy.eval()
        for p in self._model.get_wm_params():
            p.requires_grad_(False)
        for p in self._model.get_disc_params():
            p.requires_grad_(False)

        self._model._actor_layers.train()
        self._model._action_dist.train()

        H = self._policy_horizon
        gamma = float(self._discount)
        v_max = self._max_step_reward() / max(1.0 - gamma, 1e-4)
        pose_term_dist = float(getattr(self._env, "_pose_termination_dist", 1.0))

        totals: Dict[str, torch.Tensor] = {}
        for _ in range(num_batches):
            starts = self._traj_buffer.sample_starts(self._policy_batch_size)
            state = starts["state"].detach()
            motion_ids = starts["motion_id"]
            prev_norm_a = self._a_norm.normalize(starts["prev_action"].detach()).detach()
            ref = prefetch_reference_horizon(
                self._env, self._rep, motion_ids, starts["motion_time"], H
            )
            rpos0, rrot0, _, _, jrot0, _ = self._rep.unpack(state)
            body_pos, _ = self._rep.forward_kinematics(rpos0, rrot0, jrot0)

            ret = torch.zeros(state.shape[0], device=self._device)
            bound_acc = torch.zeros(state.shape[0], device=self._device)
            rate_acc = torch.zeros(state.shape[0], device=self._device)
            survival = torch.ones(state.shape[0], device=self._device)
            disc_grad_norm_val = torch.zeros((), device=self._device)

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

                reward_t, z_norm_t = self._compute_imagined_mira_reward(
                    next_state, next_body_pos, next_body_rot, ref, t
                )
                if t == 0 and z_norm_t is not None and z_norm_t.requires_grad:
                    g = torch.autograd.grad(
                        reward_t.sum(), z_norm_t, retain_graph=True, only_inputs=True
                    )[0]
                    disc_grad_norm_val = g.norm(dim=-1).mean().detach()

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
                rollout_rewards.append(reward_t.detach())
                rollout_dones.append(term_prob_t.detach())

                discount_t = gamma ** t
                ret = ret + discount_t * survival * reward_t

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
                torch.stack(rollout_rewards, dim=0),
                torch.stack(rollout_dones, dim=0),
                last_norm_obs.detach(),
                gamma,
                v_max,
            )
            step_info = {
                "bptt_return": ret.mean().detach(),
                "bptt_step_reward": torch.stack(rollout_rewards, dim=0).mean().detach(),
                "bptt_survival_end": survival.mean().detach(),
                "bptt_actor_grad_norm": actor_grad_norm.detach(),
                "bptt_bound_loss": bound_acc.mean().detach(),
                "bptt_reward_input_grad_norm": disc_grad_norm_val,
                "critic_loss": critic_loss,
            }
            for k, v in step_info.items():
                totals[k] = totals[k] + v if k in totals else v

        for p in self._model.get_wm_params():
            p.requires_grad_(True)
        for p in self._model.get_disc_params():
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
        return mult

    def _update_model(self) -> Dict[str, torch.Tensor]:
        info: Dict[str, torch.Tensor] = {}
        info["lr_mult"] = torch.tensor(self._update_lr_schedule(), device=self._device)
        if self._reward_mode != "gaussian":
            info.update(self._update_disc())

        if not self._wm_warmed_up and self._traj_buffer.size >= self._wm_horizon:
            info.update(self._update_wm(self._wm_warmup_batches))
            self._wm_warmed_up = True

        if self._traj_buffer.size >= self._wm_horizon:
            cycle_totals: Dict[str, torch.Tensor] = {}
            for _ in range(self._updates_per_iter):
                wm_info = self._update_wm(self._wm_batches_per_cycle)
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
        layout = self._model._pair_metrics
        state["mira_wm"] = {
            "monotone_schema_version": MONOTONE_SCHEMA_VERSION,
            "metrics": layout.metric_names,
            "hidden_widths": HIDDEN_WIDTHS,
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

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        # Strip duplicate alias keys produced by pre-refactor SuperMimicAgent checkpoints.
        cleaned = {
            k: v for k, v in state_dict.items()
            if not (k.startswith("_dynamics.") or k.startswith("_rep."))
        }
        return super().load_state_dict(cleaned, strict=strict, assign=assign)

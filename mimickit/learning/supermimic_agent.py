"""SuperMimic world-model BPTT agent inside MimicKit.

Supports three pluggable differentiable reward modes on the exact same
Lie-GenCoord world model, actor-critic, and 32-step imagined BPTT loop:
  - ``gaussian``: SuperMimic's Gaussian-kernel tracking reward.
  - ``mira``: MIRA's monotone 1-Lipschitz physical-error discriminator.
  - ``add``: ADD's unconstrained differential discriminator (with Both-GP).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import gymnasium.spaces as spaces
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import envs.base_env as base_env
import learning.base_agent as base_agent
import learning.diff_normalizer as diff_normalizer
import learning.distribution_gaussian_diag as distribution_gaussian_diag
import learning.experience_buffer as experience_buffer
import learning.mira_model as mira_model
import learning.nets.net_builder as net_builder
import learning.physical_error_normalizer as physical_error_normalizer
import learning.supermimic_wm as swm
import util.torch_util as torch_util


class SuperMimicModel(nn.Module):
    """Smooth LN+GELU Actor-Critic + World Model + optional MIRA/ADD discriminator."""

    def __init__(self, config: dict, env, reward_mode: str, representation: swm.LieGenCoordRepresentation):
        super().__init__()
        self.reward_mode = reward_mode
        obs_dim = int(np.prod(env.get_obs_space().shape))
        a_space = env.get_action_space()
        assert isinstance(a_space, spaces.Box), "SuperMimic requires continuous Box actions"
        action_dim = int(np.prod(a_space.shape))

        actor_hidden = tuple(int(x) for x in config.get("actor_hidden_dims", (1024, 512, 256)))
        critic_hidden = tuple(int(x) for x in config.get("critic_hidden_dims", (512, 256)))
        dyn_hidden = tuple(int(x) for x in config.get("dynamics_hidden_dims", (1024, 1024, 1024)))

        # Actor trunk: (Linear -> LN -> GELU)* -> GaussianDiag head
        self._actor_layers = self._build_trunk(obs_dim, actor_hidden)
        a_init_scale = float(config.get("actor_init_output_scale", 0.01))
        a_std_type = distribution_gaussian_diag.StdType[config.get("actor_std_type", "FIXED")]
        a_std = float(config.get("action_std", 0.05))
        self._action_dist = distribution_gaussian_diag.DistributionGaussianDiagBuilder(
            actor_hidden[-1], action_dim, std_type=a_std_type,
            init_std=a_std, init_output_scale=a_init_scale,
        )

        # Critic trunk: (Linear -> LN -> GELU)* -> Linear(1)
        self._critic_layers = self._build_trunk(obs_dim, critic_hidden)
        self._critic_out = nn.Linear(critic_hidden[-1], 1)
        nn.init.zeros_(self._critic_out.bias)

        # Differentiable World Model
        self.dynamics = swm.DynamicsModel(
            representation=representation,
            action_dim=action_dim,
            hidden_dims=dyn_hidden,
        )

        # Optional adversarial discriminator
        if reward_mode == "mira":
            self._pair_metrics = mira_model.ADDPairErrorMetrics(env)
            w0, w1 = mira_model.HIDDEN_WIDTHS
            self._disc_energy = nn.Sequential(
                mira_model.positive_diagonal_linear(self._pair_metrics.feature_dim, w0),
                mira_model.MixedELU(),
                mira_model.positive_diagonal_linear(w0, w1),
                mira_model.MixedELU(),
                mira_model.positive_diagonal_linear(w1, 1, bias=False),
            )
            self._anchor_logit = nn.Parameter(torch.zeros(()))
        elif reward_mode == "add":
            disc_net_name = config.get("disc_net", "fc_2layers_1024units")
            disc_in = {"disc_obs": env.get_disc_obs_space()}
            self._disc_layers, _ = net_builder.build_net(disc_net_name, disc_in, activation=nn.ReLU)
            disc_out_dim = torch_util.calc_layers_out_size(self._disc_layers)
            self._disc_logits = nn.Linear(disc_out_dim, 1)
            nn.init.uniform_(self._disc_logits.weight, -1.0, 1.0)
            nn.init.zeros_(self._disc_logits.bias)
        elif reward_mode != "gaussian":
            raise ValueError(f"Unsupported SuperMimic reward_mode: {reward_mode}")

    @staticmethod
    def _build_trunk(in_dim: int, hidden_dims: Tuple[int, ...]) -> nn.Sequential:
        layers: List[nn.Module] = []
        curr = in_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(curr, h), nn.LayerNorm(h), nn.GELU()])
            curr = h
        return nn.Sequential(*layers)

    def eval_actor(self, norm_obs: torch.Tensor):
        h = self._actor_layers(norm_obs)
        return self._action_dist(h)

    def eval_critic(self, norm_obs: torch.Tensor) -> torch.Tensor:
        return self._critic_out(self._critic_layers(norm_obs))

    def eval_disc(self, disc_in: torch.Tensor) -> torch.Tensor:
        if self.reward_mode == "mira":
            anchor = disc_in.new_zeros((1, disc_in.shape[-1]))
            energy = self._disc_energy(torch.cat((disc_in, anchor), dim=0))
            return self._anchor_logit - (energy[:-1] - energy[-1:])
        if self.reward_mode == "add":
            return self._disc_logits(self._disc_layers(disc_in))
        raise RuntimeError("eval_disc called in gaussian reward_mode")

    def get_actor_params(self) -> List[nn.Parameter]:
        return list(self._actor_layers.parameters()) + list(self._action_dist.parameters())

    def get_critic_params(self) -> List[nn.Parameter]:
        return list(self._critic_layers.parameters()) + list(self._critic_out.parameters())

    def get_wm_params(self) -> List[nn.Parameter]:
        return list(self.dynamics.parameters())

    def get_disc_params(self) -> List[nn.Parameter]:
        if self.reward_mode == "mira":
            return list(self._disc_energy.parameters()) + [self._anchor_logit]
        if self.reward_mode == "add":
            return list(self._disc_layers.parameters()) + list(self._disc_logits.parameters())
        return []

    def get_disc_logit_weights(self) -> torch.Tensor:
        if self.reward_mode == "mira":
            return self._disc_energy[-1].weight.flatten()
        if self.reward_mode == "add":
            return self._disc_logits.weight.flatten()
        return torch.zeros(1)


class SuperMimicAgent(base_agent.BaseAgent):
    """Differentiable World-Model + 32-step BPTT agent with pluggable reward."""

    def _load_params(self, config):
        super()._load_params(config)
        self._reward_mode = str(config.get("reward_mode", "gaussian")).lower()
        if self._reward_mode not in ("gaussian", "mira", "add"):
            raise ValueError(f"Unsupported reward_mode: {self._reward_mode}")

        # World model & replay params
        self._traj_buffer_size = int(config.get("traj_buffer_size", 512))
        self._decimation = int(config.get("decimation", 4))
        self._include_root_xy = bool(config.get("include_root_xy", False))
        self._spherical_right_mul = bool(config.get("spherical_right_mul", True))

        self._wm_lr = float(config.get("wm_lr", 2e-4))
        self._wm_horizon = int(config.get("wm_horizon", 8))
        self._wm_batch_size = int(config.get("wm_batch_size", 2048))
        self._wm_batches_per_cycle = int(config.get("wm_batches_per_cycle", 10))
        self._wm_warmup_batches = int(config.get("wm_warmup_batches", 40))

        # Bryson's-rule nominal errors (strengthened velocity supervision for 30Hz contacts)
        self._bryson_weights = {
            "root_pos": 1.0 / (float(config.get("nominal_error_root_pos", 0.01)) ** 2),
            "root_ori": 1.0 / (float(config.get("nominal_error_root_ori", 0.02)) ** 2),
            "joint_ori": 1.0 / (float(config.get("nominal_error_joint_ori", 0.1)) ** 2),
            "root_vel": 1.0 / (float(config.get("nominal_error_root_vel", 0.25)) ** 2),
            "root_avel": 1.0 / (float(config.get("nominal_error_root_avel", 0.75)) ** 2),
            "dof_vel": 1.0 / (float(config.get("nominal_error_dof_vel", 1.5)) ** 2),
        }

        # BPTT Actor-Critic params (SuperMimic defaults + Muon + cosine LR + ReturnSampler)
        self._use_muon = bool(config.get("use_muon", True))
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
        self._bptt_reward_scale = float(config.get("bptt_reward_scale", 0.12))
        self._bptt_reward_margin = float(
            config.get("bptt_reward_margin", 3.0 if self._reward_mode == "mira" else 0.0)
        )

        # SuperMimic ReturnSampler (adaptive hard-phase RSI)
        self._use_return_sampler = bool(config.get("use_return_sampler", True))
        self._rs_bins = int(config.get("return_sampler_bins", 20))
        self._rs_steepness = float(config.get("return_sampler_steepness", 15.0))
        self._rs_explore = float(config.get("return_sampler_explore", 0.4))
        self._rs_keep = float(config.get("return_sampler_keep", 0.1))
        self._rs_memory = int(config.get("return_sampler_memory", 256))

        # Discriminator params (for mira / add modes)
        self._disc_lr = float(config.get("disc_lr", 2.5e-4))
        self._disc_weight_decay = float(config.get("disc_weight_decay", 1e-4))
        self._disc_optimizer_type = str(config.get("disc_optimizer_type", "SGD")).upper()
        self._disc_buffer_size = int(config.get("disc_buffer_size", 200000))
        self._disc_replay_samples = int(config.get("disc_replay_samples", 1000))
        self._disc_batch_size = int(config.get("disc_batch_size", 4096))
        self._disc_updates_per_iter = int(config.get("disc_updates_per_iter", 16))
        self._disc_logit_reg = float(config.get("disc_logit_reg", 0.01))
        self._disc_grad_penalty = float(
            config.get("disc_grad_penalty", 0.0 if self._reward_mode == "mira" else 2.0)
        )
        self._disc_group_size_scaling = bool(config.get("disc_group_size_scaling", True))

        self._wm_warmed_up = False

    def _build_normalizers(self):
        super()._build_normalizers()
        if self._reward_mode == "mira":
            dtype = torch_util.numpy_dtype_to_torch(self._env.get_disc_obs_space().dtype)
            self._disc_obs_norm = physical_error_normalizer.PhysicalErrorNormalizer(
                device=self._device,
                dtype=dtype,
                feature_slices=mira_model.physical_feature_slices(self._env),
                group_size_scaling=self._disc_group_size_scaling,
            )
        elif self._reward_mode == "add":
            space = self._env.get_disc_obs_space()
            dtype = torch_util.numpy_dtype_to_torch(space.dtype)
            self._disc_obs_norm = diff_normalizer.DiffNormalizer(
                space.shape, device=self._device, dtype=dtype
            )
        else:
            self._disc_obs_norm = None

    def _build_model(self, config):
        self._rep = swm.LieGenCoordRepresentation(
            env=self._env,
            decimation=self._decimation,
            include_root_xy=self._include_root_xy,
            spherical_right_mul=self._spherical_right_mul,
        )
        self._model = SuperMimicModel(
            config=config["model"],
            env=self._env,
            reward_mode=self._reward_mode,
            representation=self._rep,
        )
        self._dynamics = self._model.dynamics
        contact_ids = getattr(self._env, "_contact_body_ids", None)
        if contact_ids is not None and contact_ids.numel() > 0:
            allowed = set(int(i) for i in contact_ids.detach().cpu().tolist())
            non_contact = [i for i in range(self._rep.num_joints) if i not in allowed]
            self._non_contact_body_ids = torch.tensor(non_contact, device=self._device, dtype=torch.long)
        else:
            self._non_contact_body_ids = torch.empty(0, device=self._device, dtype=torch.long)
        if self._reward_mode == "mira":
            self._pos_diff = torch.zeros(self._model._pair_metrics.feature_dim, device=self._device)
        elif self._reward_mode == "add":
            space = self._env.get_disc_obs_space()
            self._pos_diff = torch.zeros(space.shape, device=self._device)
        else:
            self._pos_diff = None

    def _build_optimizer(self, config):
        self._actor_optimizer = swm.HybridMuonAdam(
            modules=[self._model._actor_layers, self._model._action_dist],
            lr=self._policy_lr,
            betas=(0.9, self._policy_beta2),
            use_muon=self._use_muon,
            device=str(self._device),
        )
        self._critic_optimizer = swm.HybridMuonAdam(
            modules=[self._model._critic_layers, self._model._critic_out],
            lr=self._critic_lr,
            use_muon=self._use_muon,
            device=str(self._device),
        )
        self._wm_optimizer = swm.HybridMuonAdam(
            modules=[self._model.dynamics],
            lr=self._wm_lr,
            use_muon=self._use_muon,
            device=str(self._device),
        )
        disc_params = [p for p in self._model.get_disc_params() if p.requires_grad]
        if disc_params:
            if self._disc_optimizer_type == "ADAM":
                self._disc_optimizer = torch.optim.Adam(
                    disc_params, lr=self._disc_lr, weight_decay=self._disc_weight_decay
                )
            else:
                self._disc_optimizer = torch.optim.SGD(
                    disc_params, lr=self._disc_lr, momentum=0.9,
                    weight_decay=self._disc_weight_decay,
                )
        else:
            self._disc_optimizer = None

    def _get_optimizers(self):
        opts = {
            "actor": self._actor_optimizer,
            "critic": self._critic_optimizer,
            "wm": self._wm_optimizer,
        }
        if self._disc_optimizer is not None:
            opts["disc"] = self._disc_optimizer
        return opts

    def _sync_optimizer(self):
        return

    def _get_exp_buffer_length(self):
        return self._steps_per_iter

    def _build_exp_buffer(self, config):
        super()._build_exp_buffer(config)
        num_envs = self.get_num_envs()
        action_dim = int(self.get_action_size())
        self._traj_buffer = swm.CircularTrajectoryBuffer(
            num_envs=num_envs,
            capacity=self._traj_buffer_size,
            state_dim=self._rep.full_state_dim,
            action_dim=action_dim,
            device=torch.device(self._device),
        )
        self._prev_env_action = torch.zeros((num_envs, action_dim), device=self._device)
        if self._reward_mode in ("mira", "add"):
            self._disc_buffer = experience_buffer.ExperienceBuffer(
                buffer_length=self._disc_buffer_size,
                batch_size=1,
                device=self._device,
            )
        else:
            self._disc_buffer = None

        # Hook SuperMimic ReturnSampler onto env._sample_motion_times in TRAIN mode
        self._return_sampler = None
        if self._use_return_sampler and hasattr(self._env, "_sample_motion_times") and hasattr(self._env, "_motion_lib"):
            self._return_sampler = swm.PhaseReturnSampler(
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
            orig_sample = self._env._sample_motion_times
            sampler = self._return_sampler
            env_ref = self._env

            def _return_sampled_motion_times(n):
                if env_ref._mode == base_env.EnvMode.TRAIN and env_ref._rand_reset:
                    motion_ids = env_ref._motion_lib.sample_motions(n)
                    motion_lens = env_ref._motion_lib.get_motion_length(motion_ids)
                    motion_times = sampler.sample_times(motion_lens)
                    return motion_ids, motion_times
                return orig_sample(n)

            self._env._sample_motion_times = _return_sampled_motion_times

    def _reset_envs(self, env_ids=None):
        # Full env reset (e.g., after periodic test_model) breaks temporal continuity
        # in the circular trajectory buffer; mark the previous frame done to avoid
        # teleport seams inside 8-step world-model windows.
        if (
            env_ids is None
            and self._mode == base_agent.AgentMode.TRAIN
            and hasattr(self, "_traj_buffer")
            and self._traj_buffer.size > 0
        ):
            last_idx = (self._traj_buffer.ptr - 1) % self._traj_buffer.capacity
            self._traj_buffer.dones[:, last_idx] = True
            self._prev_env_action.zero_()
        return super()._reset_envs(env_ids)

    def _init_iter(self):
        super()._init_iter()
        self._exp_buffer.reset()
        self._iter_states: List[torch.Tensor] = []
        self._iter_actions: List[torch.Tensor] = []
        self._iter_bad_env_count = 0

    def _decide_action(self, obs, info):
        obs_safe = torch.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
        norm_obs = self._obs_norm.normalize(obs_safe)
        norm_a_dist = self._model.eval_actor(norm_obs)
        norm_a = norm_a_dist.mode
        if self._mode == base_agent.AgentMode.TRAIN and self._collect_action_noise > 0.0:
            norm_a = norm_a + self._collect_action_noise * torch.randn_like(norm_a)
        norm_a = torch.nan_to_num(norm_a, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0).detach()
        a = self._a_norm.unnormalize(norm_a)
        return a, {}

    @staticmethod
    def _is_sane(x: torch.Tensor, limit: float = 200.0) -> torch.Tensor:
        return torch.isfinite(x).all(dim=-1) & (x.abs().max(dim=-1).values < limit)

    def _record_data_pre_step(self, obs, info, action, action_info):
        # Reject NaN or PhysX-exploded states (e.g., 1e26 velocity spikes) so a
        # single transient solver blowup can never corrupt normalizer scales.
        finite_obs = self._is_sane(obs, 200.0)
        state = self._rep.pack_from_env(self._env)
        finite_state = self._is_sane(state, 200.0)
        self._pending_finite = finite_obs & finite_state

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
        if self._pending_finite.any():
            self._iter_states.append(state_clean[self._pending_finite])
            self._iter_actions.append(action_clean[self._pending_finite])

    def _step_env(self, action):
        obs, r, done, info = super()._step_env(action)
        bad = ~self._is_sane(obs, 200.0)
        if bad.any():
            done[bad] = base_env.DoneFlags.FAIL.value
            obs = torch.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0).clamp(-200.0, 200.0)
            r = torch.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
        return obs, r, done, info

    def _record_data_post_step(self, next_obs, reward, done, next_info):
        next_finite = self._is_sane(next_obs, 200.0)
        disc_sane = (
            self._is_sane(next_info["disc_obs"], 200.0)
            if self._reward_mode in ("mira", "add") else next_finite
        )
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
            action=self._pending_action,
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
        if self._reward_mode in ("mira", "add"):
            d_obs = torch.nan_to_num(next_info["disc_obs"], nan=0.0, posinf=0.0, neginf=0.0).clamp(-200.0, 200.0)
            d_demo = torch.nan_to_num(next_info["disc_obs_demo"], nan=0.0, posinf=0.0, neginf=0.0).clamp(-200.0, 200.0)
            self._exp_buffer.record("disc_obs", d_obs)
            self._exp_buffer.record("disc_obs_demo", d_demo)
            self._exp_buffer.record("disc_valid", (~bad_env).float())

    def _build_train_data(self):
        # Update observation & dynamics normalizers BEFORE training on this iteration
        if self._need_normalizer_update():
            self._obs_norm.update()
        if self._iter_states:
            fresh_states = torch.cat(self._iter_states, dim=0)
            fresh_actions = torch.cat(self._iter_actions, dim=0)
            self._dynamics.update_normalization(fresh_states, fresh_actions)

        info: Dict[str, torch.Tensor] = {}
        if self._reward_mode in ("mira", "add"):
            disc_obs = self._exp_buffer.get_data_flat("disc_obs")
            disc_obs_demo = self._exp_buffer.get_data_flat("disc_obs_demo")
            disc_valid = self._exp_buffer.get_data_flat("disc_valid") > 0.5
            if disc_valid.any():
                disc_obs_v = disc_obs[disc_valid]
                disc_obs_demo_v = disc_obs_demo[disc_valid]
            else:
                disc_obs_v = disc_obs
                disc_obs_demo_v = disc_obs_demo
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

            if self._reward_mode == "mira":
                with torch.no_grad():
                    metrics = self._pair_error_metrics_chunked(disc_obs_v, disc_obs_demo_v)
                    m_fin = self._is_sane(metrics, 100.0)
                    metrics = metrics[m_fin]
                    if self._need_normalizer_update() and metrics.shape[0] > 0:
                        self._disc_obs_norm.record(metrics)
                        self._disc_obs_norm.update()
                    norm_err = self._disc_obs_norm.normalize(metrics)
                    logits = self._model.eval_disc(norm_err).squeeze(-1)
                    disc_r = swm.softplus_disc_reward(logits)
                    info["disc_reward_mean"] = disc_r.mean()
                    info["disc_reward_std"] = disc_r.std()
                    info["bad_physx_frames"] = torch.tensor(
                        float(self._iter_bad_env_count), device=self._device
                    )
                    # Update SuperMimic ReturnSampler from this rollout's per-step MIRA returns
                    if self._return_sampler is not None:
                        all_obs = self._exp_buffer.get_data("disc_obs")       # (T, E, D)
                        all_demo = self._exp_buffer.get_data("disc_obs_demo") # (T, E, D)
                        all_phase = self._exp_buffer.get_data("diag_phase")   # (T, E)
                        all_done = self._exp_buffer.get_data("done")          # (T, E)
                        T_len, E_len = all_phase.shape
                        flat_m = self._pair_error_metrics_chunked(
                            all_obs.reshape(-1, all_obs.shape[-1]),
                            all_demo.reshape(-1, all_demo.shape[-1]),
                        )
                        flat_m = torch.nan_to_num(flat_m, nan=10.0, posinf=10.0, neginf=0.0).clamp(0.0, 100.0)
                        flat_l = self._model.eval_disc(self._disc_obs_norm.normalize(flat_m)).squeeze(-1)
                        step_r = (
                            self._bptt_reward_scale
                            * swm.softplus_disc_reward(flat_l, margin=self._bptt_reward_margin)
                        ).reshape(T_len, E_len)
                        v_max_curr = self._max_step_reward() / max(1.0 - float(self._discount), 1e-4)
                        for t_rs in range(T_len):
                            d_t = all_done[t_rs]
                            term_t = d_t == base_env.DoneFlags.FAIL.value
                            trunc_t = (d_t == base_env.DoneFlags.TIME.value) | (d_t == base_env.DoneFlags.SUCC.value)
                            self._return_sampler.record(
                                all_phase[t_rs], step_r[t_rs], term_t, trunc_t, v_max=v_max_curr
                            )
                        info["rs_max_bin_prob"] = self._return_sampler.probs.max()
                        info["rs_min_bin_val"] = self._return_sampler.value.min()
            else:
                with torch.no_grad():
                    raw_diff = disc_obs_demo_v - disc_obs_v
                    d_fin = torch.isfinite(raw_diff).all(dim=-1)
                    raw_diff = raw_diff[d_fin]
                    if self._need_normalizer_update() and raw_diff.shape[0] > 0:
                        self._disc_obs_norm.record(raw_diff)
                        self._disc_obs_norm.update()
                    norm_diff = self._disc_obs_norm.normalize(raw_diff)
                    logits = self._model.eval_disc(norm_diff).squeeze(-1)
                    disc_r = swm.softplus_disc_reward(logits)
                    info["disc_reward_mean"] = disc_r.mean()
                    info["disc_reward_std"] = disc_r.std()
        return info

    def _update_normalizers(self):
        # Already flushed in _build_train_data so WM/Disc/BPTT see updated stats immediately.
        return

    @torch.no_grad()
    def _pair_error_metrics_chunked(self, policy: torch.Tensor, reference: torch.Tensor,
                                    chunk: int = 8192) -> torch.Tensor:
        if policy.shape[0] == 0:
            return policy.new_zeros((0, self._model._pair_metrics.feature_dim))
        return torch.cat(
            [self._model._pair_metrics(p, r) for p, r in zip(policy.split(chunk), reference.split(chunk))],
            dim=0,
        )

    # ------------------------------------------------------------------
    # Discriminator Update (MIRA or ADD)
    # ------------------------------------------------------------------

    def _update_disc(self) -> Dict[str, torch.Tensor]:
        if self._disc_optimizer is None or self._disc_buffer is None:
            return {}
        self._model.train()
        for p in self._model.get_disc_params():
            p.requires_grad_(True)

        totals: Dict[str, torch.Tensor] = {}
        steps = max(1, self._disc_updates_per_iter)
        for _ in range(steps):
            batch = self._exp_buffer.sample(self._disc_batch_size)
            replay = self._disc_buffer.sample(batch["disc_obs"].shape[0])
            policy = torch.cat((batch["disc_obs"], replay["disc_obs"]), dim=0)
            reference = torch.cat((batch["disc_obs_demo"], replay["disc_obs_demo"]), dim=0)

            if self._reward_mode == "mira":
                with torch.no_grad():
                    metrics = self._pair_error_metrics_chunked(policy, reference)
                    m_sane = self._is_sane(metrics, 100.0)
                    if m_sane.any():
                        metrics = metrics[m_sane]
                    normalized = self._disc_obs_norm.normalize(metrics)
                scores = self._model.eval_disc(
                    torch.cat((self._pos_diff.unsqueeze(0), normalized), dim=0)
                ).squeeze(-1)
                pos_logit, neg_logit = scores[:1], scores[1:]
                pos_loss = F.binary_cross_entropy_with_logits(pos_logit, torch.ones_like(pos_logit))
                neg_loss = F.binary_cross_entropy_with_logits(neg_logit, torch.zeros_like(neg_logit))
                cls_loss = 0.5 * (pos_loss + neg_loss)
                logit_reg = self._disc_logit_reg * self._model.get_disc_logit_weights().square().sum()
                gp = scores.new_zeros(())
                loss = cls_loss + logit_reg
            else:
                raw_diff = reference - policy
                norm_diff = self._disc_obs_norm.normalize(raw_diff).detach().requires_grad_(True)
                pos_diff = self._pos_diff.unsqueeze(0).detach().requires_grad_(True)
                neg_logit = self._model.eval_disc(norm_diff).squeeze(-1)
                pos_logit = self._model.eval_disc(pos_diff).squeeze(-1)
                pos_loss = F.binary_cross_entropy_with_logits(pos_logit, torch.ones_like(pos_logit))
                neg_loss = F.binary_cross_entropy_with_logits(neg_logit, torch.zeros_like(neg_logit))
                cls_loss = 0.5 * (pos_loss + neg_loss)

                neg_grad = torch.autograd.grad(
                    neg_logit, norm_diff, torch.ones_like(neg_logit),
                    create_graph=True, retain_graph=True, only_inputs=True,
                )[0]
                pos_grad = torch.autograd.grad(
                    pos_logit, pos_diff, torch.ones_like(pos_logit),
                    create_graph=True, retain_graph=True, only_inputs=True,
                )[0]
                gp = 0.5 * (neg_grad.square().sum(-1).mean() + pos_grad.square().sum(-1).mean())
                logit_reg = self._disc_logit_reg * self._model.get_disc_logit_weights().square().sum()
                loss = cls_loss + self._disc_grad_penalty * gp + logit_reg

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
                "disc_gp": gp.detach(),
                "disc_pos_logit": pos_logit.mean().detach(),
                "disc_neg_logit": neg_logit.mean().detach(),
                "disc_pos_acc": (pos_logit > 0).float().mean().detach(),
                "disc_neg_acc": (neg_logit < 0).float().mean().detach(),
            }
            for k, v in step_info.items():
                totals[k] = totals[k] + v if k in totals else v

        return {k: v / float(steps) for k, v in totals.items()}

    # ------------------------------------------------------------------
    # World Model Supervised Update (SuperMimic Bryson's-Rule Multi-Step)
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
            pred_states = torch.stack(preds, dim=1)
            loss, metrics = self._compute_wm_loss(pred_states, states_seq[:, 1:])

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
    # Differentiable Imagined BPTT + GAE Critic Update
    # ------------------------------------------------------------------

    def _max_step_reward(self) -> float:
        if self._reward_mode == "gaussian":
            return 5.0 * self._rep.dt
        if self._reward_mode == "mira":
            return float(
                self._bptt_reward_scale
                * swm.softplus_disc_reward(
                    self._model._anchor_logit.detach(), margin=self._bptt_reward_margin
                ).item()
            )
        # ADD has no structural upper bound; use clipped softplus cap
        return float(self._bptt_reward_scale * 9.21034)

    def _compute_imagined_step_reward(
        self,
        next_state: torch.Tensor,
        next_body_pos: torch.Tensor,
        next_body_rot: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
        ref: Dict[str, torch.Tensor],
        t: int,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Return (reward, optional tensor for input-gradient diagnostics)."""
        if self._reward_mode == "gaussian":
            r = swm.compute_gaussian_tracking_reward(
                rep=self._rep,
                state=next_state,
                body_pos=next_body_pos,
                body_rot=next_body_rot,
                action=action,
                prev_action=prev_action,
                ref_root_pos=ref["ref_root_pos"][t],
                ref_root_rot=ref["ref_root_rot"][t],
                ref_root_vel=ref["ref_root_vel"][t],
                ref_root_avel=ref["ref_root_avel"][t],
                ref_dof_vel=ref["ref_dof_vel"][t],
                ref_body_pos=ref["ref_body_pos"][t],
                ref_body_rot=ref["ref_body_rot"][t],
                dt=self._rep.dt,
                action_rate_weight=self._action_rate_weight,
            )
            return r, None

        if self._reward_mode == "mira":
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
            )
            z_norm = self._disc_obs_norm.normalize(z)
            logits = self._model.eval_disc(z_norm).squeeze(-1)
            r = self._bptt_reward_scale * swm.softplus_disc_reward(
                logits, margin=self._bptt_reward_margin
            )
            return r, z_norm

        # ADD mode
        global_obs = bool(self._env._global_obs)
        disc_obs = self._rep.compute_add_disc_obs(next_state, next_body_pos, global_obs=global_obs)
        with torch.no_grad():
            ref_state = torch.cat(
                (ref["ref_root_pos"][t], ref["ref_root_rot"][t],
                 ref["ref_root_vel"][t], ref["ref_root_avel"][t],
                 ref["ref_joint_rot"][t].flatten(-2), ref["ref_dof_vel"][t]),
                dim=-1,
            )
            ref_disc_obs = self._rep.compute_add_disc_obs(
                ref_state, ref["ref_body_pos"][t], global_obs=global_obs
            )
        raw_diff = ref_disc_obs - disc_obs
        norm_diff = self._disc_obs_norm.normalize(raw_diff)
        logits = self._model.eval_disc(norm_diff).squeeze(-1)
        r = self._bptt_reward_scale * swm.softplus_disc_reward(logits)
        return r, norm_diff

    def _update_policy_bptt(self, num_batches: int) -> Dict[str, torch.Tensor]:
        if self._traj_buffer.size == 0:
            return {}

        # Freeze WM & Discriminator during BPTT (input grads still flow!)
        self._dynamics.eval()
        for p in self._model.get_wm_params():
            p.requires_grad_(False)
        for p in self._model.get_disc_params():
            p.requires_grad_(False)
        if self._reward_mode == "mira":
            self._model._disc_energy.eval()
        elif self._reward_mode == "add":
            self._model._disc_layers.eval()
            self._model._disc_logits.eval()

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
            prev_action = starts["prev_action"].detach()
            motion_ids = starts["motion_id"]
            motion_times0 = starts["motion_time"]

            ref = swm.prefetch_reference_horizon(
                self._env, self._rep, motion_ids, motion_times0, H
            )
            rpos0, rrot0, _, _, jrot0, _ = self._rep.unpack(state)
            body_pos, _ = self._rep.forward_kinematics(rpos0, rrot0, jrot0)

            ret = torch.zeros(state.shape[0], device=self._device)
            bound_acc = torch.zeros(state.shape[0], device=self._device)
            rate_acc = torch.zeros(state.shape[0], device=self._device)
            survival = torch.ones(state.shape[0], device=self._device)
            disc_grad_norm_val = torch.zeros((), device=self._device)
            prev_norm_a = self._a_norm.normalize(prev_action).detach()

            rollout_obs: List[torch.Tensor] = []
            rollout_rewards: List[torch.Tensor] = []
            rollout_dones: List[torch.Tensor] = []

            for t in range(H):
                obs_t = self._rep.compute_actor_obs(
                    state=state,
                    body_pos=body_pos,
                    env=self._env,
                    tar_root_pos=ref.get("tar_root_pos")[t] if "tar_root_pos" in ref else None,
                    tar_root_rot=ref.get("tar_root_rot")[t] if "tar_root_rot" in ref else None,
                    tar_joint_rot=ref.get("tar_joint_rot")[t] if "tar_joint_rot" in ref else None,
                    tar_key_pos=ref.get("tar_key_pos")[t] if "tar_key_pos" in ref else None,
                    motion_phase=ref.get("obs_phase")[t] if "obs_phase" in ref else None,
                )
                norm_obs_t = self._obs_norm.normalize(obs_t)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=norm_obs_t.is_cuda):
                    norm_a_raw = self._model.eval_actor(norm_obs_t).mode.float()

                # Match real CharEnv._apply_action clamping inside WM rollout
                # while keeping smooth bound penalty gradients on norm_a_raw.
                norm_a_clamped = norm_a_raw.clamp(-1.0, 1.0)
                action_t = self._a_norm.unnormalize(norm_a_clamped)
                next_state = self._dynamics(state, action_t)
                nrpos, nrrot, _, _, njrot, _ = self._rep.unpack(next_state)
                next_body_pos, next_body_rot = self._rep.forward_kinematics(nrpos, nrrot, njrot)

                reward_t, disc_in_t = self._compute_imagined_step_reward(
                    next_state, next_body_pos, next_body_rot, action_t, prev_action, ref, t
                )
                if t == 0 and disc_in_t is not None and disc_in_t.requires_grad:
                    g = torch.autograd.grad(
                        reward_t.sum(), disc_in_t, retain_graph=True, only_inputs=True
                    )[0]
                    disc_grad_norm_val = g.norm(dim=-1).mean().detach()

                term_prob_t = swm.compute_soft_termination(
                    root_pos=nrpos,
                    root_rot=nrrot,
                    body_pos=next_body_pos,
                    ref_root_pos=ref["ref_root_pos"][t],
                    ref_root_rot=ref["ref_root_rot"][t],
                    ref_body_pos=ref["ref_body_pos"][t],
                    pose_termination_dist=pose_term_dist,
                    termination_softness=self._termination_softness,
                    non_contact_body_ids=self._non_contact_body_ids,
                )
                term_prob_t = torch.where(ref["clip_end"][t], torch.ones_like(term_prob_t), term_prob_t)

                rollout_obs.append(norm_obs_t.detach())
                rollout_rewards.append(reward_t.detach())
                rollout_dones.append(term_prob_t.detach())

                discount_t = gamma ** t
                ret = ret + discount_t * survival * reward_t

                if self._action_bound_weight > 0.0:
                    viol_min = torch.clamp_max(norm_a_raw + 1.0, 0.0)
                    viol_max = torch.clamp_min(norm_a_raw - 1.0, 0.0)
                    bound_t = (viol_min.square() + viol_max.square()).sum(dim=-1)
                    bound_acc = bound_acc + discount_t * survival * (self._rep.dt * bound_t)

                if self._action_rate_weight > 0.0 and self._reward_mode != "gaussian":
                    rate_t = (norm_a_clamped - prev_norm_a).square().sum(dim=-1)
                    rate_acc = rate_acc + discount_t * survival * (self._rep.dt * rate_t)

                if self._survival_masking:
                    survival = survival * (1.0 - term_prob_t)

                state = next_state
                body_pos = next_body_pos
                prev_action = action_t
                prev_norm_a = norm_a_clamped

            # Bootstrap value at t = H
            last_obs = self._rep.compute_actor_obs(
                state=state,
                body_pos=body_pos,
                env=self._env,
                tar_root_pos=ref.get("tar_root_pos")[H] if "tar_root_pos" in ref else None,
                tar_root_rot=ref.get("tar_root_rot")[H] if "tar_root_rot" in ref else None,
                tar_joint_rot=ref.get("tar_joint_rot")[H] if "tar_joint_rot" in ref else None,
                tar_key_pos=ref.get("tar_key_pos")[H] if "tar_key_pos" in ref else None,
                motion_phase=ref.get("obs_phase")[H] if "obs_phase" in ref else None,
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

            # GAE Critic Fit on imagined rollout
            obs_stack = torch.stack(rollout_obs, dim=0)        # (H, B, obs_dim)
            rew_stack = torch.stack(rollout_rewards, dim=0)    # (H, B)
            done_stack = torch.stack(rollout_dones, dim=0)     # (H, B)
            with torch.no_grad():
                vals = self._model.eval_critic(obs_stack.reshape(-1, obs_stack.shape[-1])).reshape(H, -1)
                last_v_det = self._model.eval_critic(last_norm_obs.detach()).squeeze(-1).clamp(max=v_max)
                targets = swm.compute_gae_returns(
                    vals, last_v_det, rew_stack, done_stack, gamma, self._td_lambda
                ).clamp(max=v_max)

            for p in self._model.get_critic_params():
                p.requires_grad_(True)
            self._model._critic_layers.train()
            self._model._critic_out.train()

            flat_obs = obs_stack.reshape(-1, obs_stack.shape[-1])
            flat_tar = targets.reshape(-1)
            n_total = (flat_tar.shape[0] // self._critic_minibatches) * self._critic_minibatches
            critic_losses: List[torch.Tensor] = []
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
                    critic_losses.append(c_loss.detach())

            step_info = {
                "bptt_return": ret.mean().detach(),
                "bptt_step_reward": rew_stack.mean().detach(),
                "bptt_survival_end": survival.mean().detach(),
                "bptt_actor_grad_norm": actor_grad_norm.detach(),
                "bptt_bound_loss": bound_acc.mean().detach(),
                "bptt_reward_input_grad_norm": disc_grad_norm_val,
                "critic_loss": torch.stack(critic_losses).mean(),
            }
            for k, v in step_info.items():
                totals[k] = totals[k] + v if k in totals else v

        # Restore requires_grad on WM & Discriminator
        for p in self._model.get_wm_params():
            p.requires_grad_(True)
        for p in self._model.get_disc_params():
            p.requires_grad_(True)

        return {k: v / float(num_batches) for k, v in totals.items()}

    def _update_lr_schedule(self) -> float:
        if self._lr_decay_iters <= 0 or self._lr_min_ratio >= 1.0:
            return 1.0
        prog = min(1.0, float(self._iter) / float(self._lr_decay_iters))
        mult = self._lr_min_ratio + 0.5 * (1.0 - self._lr_min_ratio) * (1.0 + math.cos(math.pi * prog))
        self._actor_optimizer.set_lr(self._policy_lr * mult)
        self._critic_optimizer.set_lr(self._critic_lr * mult)
        self._wm_optimizer.set_lr(self._wm_lr * mult)
        return mult

    def _update_model(self):
        info: Dict[str, torch.Tensor] = {}
        lr_mult = self._update_lr_schedule()
        info["lr_mult"] = torch.tensor(lr_mult, device=self._device)

        # 1. Discriminator update (MIRA / ADD)
        if self._reward_mode in ("mira", "add"):
            info.update(self._update_disc())

        # 2. One-time WM warmup before first BPTT step so world model is physically grounded
        if not self._wm_warmed_up and self._traj_buffer.size >= self._wm_horizon:
            warmup_info = self._update_wm(self._wm_warmup_batches)
            info.update(warmup_info)
            self._wm_warmed_up = True

        # 3. Interleaved WM + 32-step BPTT updates (SuperMimic core loop)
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

        # Release excess PyTorch allocator cache so PhysX raw cudaMalloc never starves
        if torch.cuda.is_available() and torch.device(self._device).type == "cuda":
            if torch.cuda.memory_reserved(self._device) > 5 * 1024 * 1024 * 1024:
                torch.cuda.empty_cache()

        return info

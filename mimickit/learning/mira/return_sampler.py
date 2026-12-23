"""SuperMimic adaptive hard-phase reset sampler (ReturnSampler)."""

from __future__ import annotations

from typing import Optional

import torch

import envs.base_env as base_env


class PhaseReturnSampler:
    """Adaptive phase-bin reset sampler ported from SuperMimic's ReturnSampler.

    Tracks discounted return V[b] per normalized motion-phase bin and shifts
    training reset probability toward low-return hard bins while preserving
    task-defined reset constraints (such as fixed-start soccer or hybrid
    start0/pregrasp resets in CarryEnv).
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
        self._next_bins_buf = torch.zeros_like(self._bins_buf)
        self._rewards = torch.zeros(shape, device=device)
        self._terminated = torch.zeros(shape, dtype=torch.bool, device=device)
        self._truncated = torch.zeros(shape, dtype=torch.bool, device=device)
        self._step = 0

    def attach_to_env(self, env) -> None:
        """Hook adaptive sampling onto ``env._sample_motion_times`` in TRAIN mode."""
        if not (hasattr(env, "_sample_motion_times") and hasattr(env, "_motion_lib")):
            return
        # Environments with bounded pre-impact windows (Soccer) keep their native sampler.
        if hasattr(env, "_impact_time"):
            return
        orig_sample = env._sample_motion_times

        def _sampled_motion_times(n):
            if env._mode == base_env.EnvMode.TRAIN and env._rand_reset:
                motion_ids = env._motion_lib.sample_motions(n)
                motion_lens = env._motion_lib.get_motion_length(motion_ids)
                motion_times = self.sample_times(motion_lens)
                # Respect hybrid start0 / pregrasp reset proportions (e.g. CarryEnv)
                start0_prob = float(getattr(env, "_start0_prob", 0.0))
                focus_prob = float(getattr(env, "_focus_reset_prob", 0.0))
                if start0_prob > 0.0 or focus_prob > 0.0:
                    coin = torch.rand_like(motion_times)
                    if focus_prob > 0.0 and hasattr(env, "_focus_reset_frames"):
                        f_start, f_end = env._focus_reset_frames
                        frames = torch.randint(f_start, f_end, motion_times.shape, device=motion_times.device)
                        motion_times = torch.where(
                            coin >= 1.0 - focus_prob,
                            env._reference.time_at(frames),
                            motion_times,
                        )
                    if start0_prob > 0.0:
                        motion_times = motion_times.masked_fill(coin < start0_prob, 0.0)
                return motion_ids, motion_times
            return orig_sample(n)

        env._sample_motion_times = _sampled_motion_times

    def _phase_to_bin(self, phase: torch.Tensor) -> torch.Tensor:
        return (phase.clamp(0.0, 0.99999) * self.bin_count).long()

    @torch.no_grad()
    def record(
        self,
        phase: torch.Tensor,
        rewards: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        *,
        next_phase: torch.Tensor,
        v_max: Optional[float] = None,
    ) -> Optional[torch.Tensor]:
        if v_max is not None and v_max > 1e-3:
            self.v_max = float(v_max)
        col = self._step
        self._bins_buf[:, col] = self._phase_to_bin(phase)
        self._next_bins_buf[:, col] = self._phase_to_bin(next_phase)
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
        # A simulation tick need not cross a bin boundary. The post-step phase
        # also distinguishes wrapping motions from clips clamped at their end.
        next_val = torch.where(
            self._terminated,
            torch.zeros_like(self._rewards),
            self.value[self._next_bins_buf],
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

        scale = max(float(self.horizon) * 0.5, 1.0)
        eff_cnt = bin_cnt / scale
        eff_sum = bin_sum / scale
        self.count = self.count.clamp(max=self.memory) + eff_cnt
        self.value = torch.where(
            eff_cnt > 0,
            self.value + (eff_sum - eff_cnt * self.value) / self.count.clamp_min(1e-6),
            self.value,
        )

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

    def state_dict(self) -> dict:
        return {
            "value": self.value.detach().cpu(),
            "count": self.count.detach().cpu(),
            "effort": self.effort.detach().cpu(),
            "probs": self.probs.detach().cpu(),
            "v_max": self.v_max,
        }

    def load_state_dict(self, state: dict) -> None:
        self.value.copy_(state["value"].to(self.device))
        self.count.copy_(state["count"].to(self.device))
        self.effort.copy_(state["effort"].to(self.device))
        self.probs.copy_(state["probs"].to(self.device))
        self.v_max = max(float(state.get("v_max", self.v_max)), 1e-3)

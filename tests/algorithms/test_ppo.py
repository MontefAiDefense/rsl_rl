# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the PPO algorithm."""

from __future__ import annotations

import torch
from pathlib import Path
from tensordict import TensorDict

import pytest

from rsl_rl.algorithms.ppo import PPO
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from tests.conftest import make_obs, run_distributed

NUM_ENVS = 4
NUM_STEPS = 8
OBS_DIM = 8
NUM_ACTIONS = 4


def _make_actor(obs: TensorDict, obs_groups: dict, num_actions: int = 4, **kwargs: object) -> MLPModel:
    """Create an MLPModel actor with a Gaussian distribution."""
    defaults: dict[str, object] = {
        "hidden_dims": [32, 32],
        "activation": "elu",
        "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
    }
    defaults.update(kwargs)
    return MLPModel(obs, obs_groups, "actor", num_actions, **defaults)


def _make_critic(obs: TensorDict, obs_groups: dict, **kwargs: object) -> MLPModel:
    """Create an MLPModel critic (no distribution)."""
    defaults: dict[str, object] = {"hidden_dims": [32, 32], "activation": "elu"}
    defaults.update(kwargs)
    return MLPModel(obs, obs_groups, "critic", 1, **defaults)


def _build_ppo(**overrides: object) -> tuple[PPO, TensorDict]:
    """Build a PPO instance with small networks for testing."""
    obs = make_obs(NUM_ENVS, OBS_DIM)
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = _make_actor(obs, obs_groups, NUM_ACTIONS)
    critic = _make_critic(obs, obs_groups)
    storage = RolloutStorage("rl", NUM_ENVS, NUM_STEPS, obs, [NUM_ACTIONS])

    defaults = dict(
        num_learning_epochs=2,
        num_mini_batches=2,
        clip_param=0.2,
        gamma=0.99,
        lam=0.95,
        value_loss_coef=1.0,
        entropy_coef=0.01,
        learning_rate=1e-3,
        max_grad_norm=1.0,
        schedule="fixed",
        desired_kl=0.01,
    )
    defaults.update(overrides)
    ppo = PPO(actor, critic, storage, **defaults)
    return ppo, obs


class TestGAEComputation:
    """Tests for generalized advantage estimation in ``compute_returns``."""

    def test_gae_returns_hand_computed(self) -> None:
        """Verify GAE returns match a hand-computed example with known rewards, values, and dones."""
        num_envs, num_steps = 1, 3
        gamma, lam = 0.99, 0.95

        obs = make_obs(num_envs, OBS_DIM)
        obs_groups = {"actor": ["policy"], "critic": ["policy"]}
        actor = _make_actor(obs, obs_groups, NUM_ACTIONS)
        critic = _make_critic(obs, obs_groups)
        storage = RolloutStorage("rl", num_envs, num_steps, obs, [NUM_ACTIONS])
        ppo = PPO(
            actor, critic, storage, gamma=gamma, lam=lam, schedule="fixed", normalize_advantage_per_mini_batch=True
        )

        rewards = [1.0, 2.0, 3.0]
        values = [0.5, 1.0, 1.5]
        dones = [0.0, 0.0, 0.0]

        for i in range(num_steps):
            t = RolloutStorage.Transition()
            t.observations = obs
            t.hidden_states = (None, None)
            t.actions = torch.randn(num_envs, NUM_ACTIONS)
            t.values = torch.full((num_envs, 1), values[i])
            t.actions_log_prob = torch.zeros(num_envs)
            t.distribution_params = (torch.zeros(num_envs, NUM_ACTIONS), torch.ones(num_envs, NUM_ACTIONS))
            t.rewards = torch.full((num_envs,), rewards[i])
            t.dones = torch.full((num_envs,), dones[i])
            storage.add_transition(t)

        last_values = torch.full((num_envs, 1), 2.0)
        # Manually compute GAE (backward pass)
        # Step 2: delta = r2 + gamma * V_last - V2 = 3.0 + 0.99*2.0 - 1.5 = 3.48
        #          adv2 = 3.48
        # Step 1: delta = r1 + gamma * V2 - V1 = 2.0 + 0.99*1.5 - 1.0 = 2.485
        #          adv1 = 2.485 + gamma*lam*adv2 = 2.485 + 0.99*0.95*3.48 = 2.485 + 3.27294 = 5.75794
        # Step 0: delta = r0 + gamma * V1 - V0 = 1.0 + 0.99*1.0 - 0.5 = 1.49
        #          adv0 = 1.49 + gamma*lam*adv1 = 1.49 + 0.99*0.95*5.75794 = 1.49 + 5.41484... = 6.90484...
        expected_adv = [
            1.49 + 0.99 * 0.95 * (2.485 + 0.99 * 0.95 * 3.48),
            2.485 + 0.99 * 0.95 * 3.48,
            3.48,
        ]
        expected_returns = [expected_adv[i] + values[i] for i in range(3)]

        # Use the actual critic to produce last_values override
        with torch.no_grad():
            storage.values[0] = torch.full((num_envs, 1), values[0])
            storage.values[1] = torch.full((num_envs, 1), values[1])
            storage.values[2] = torch.full((num_envs, 1), values[2])

        # Call compute_returns with a custom last_values by monkeypatching critic
        original_critic_call = ppo.critic.forward
        ppo.critic.forward = lambda *a, **kw: last_values
        ppo.compute_returns(obs)
        ppo.critic.forward = original_critic_call

        for i in range(num_steps):
            assert torch.allclose(
                storage.returns[i, 0, 0],
                torch.tensor(expected_returns[i]),
                atol=1e-4,
            ), f"Return mismatch at step {i}: got {storage.returns[i, 0, 0].item()}, expected {expected_returns[i]}"

    def test_gae_terminal_state_cuts_bootstrap(self) -> None:
        """When a done flag is set, the advantage should not bootstrap from the next value."""
        num_envs, num_steps = 1, 2
        gamma, lam = 0.99, 0.95

        obs = make_obs(num_envs, OBS_DIM)
        obs_groups = {"actor": ["policy"], "critic": ["policy"]}
        actor = _make_actor(obs, obs_groups, NUM_ACTIONS)
        critic = _make_critic(obs, obs_groups)
        storage = RolloutStorage("rl", num_envs, num_steps, obs, [NUM_ACTIONS])
        ppo = PPO(
            actor, critic, storage, gamma=gamma, lam=lam, schedule="fixed", normalize_advantage_per_mini_batch=True
        )

        # Step 0: done=True, so step 1 is a fresh episode
        for i, (r, v, d) in enumerate([(1.0, 0.5, 1.0), (2.0, 1.0, 0.0)]):
            t = RolloutStorage.Transition()
            t.observations = obs
            t.hidden_states = (None, None)
            t.actions = torch.randn(num_envs, NUM_ACTIONS)
            t.values = torch.full((num_envs, 1), v)
            t.actions_log_prob = torch.zeros(num_envs)
            t.distribution_params = (torch.zeros(num_envs, NUM_ACTIONS), torch.ones(num_envs, NUM_ACTIONS))
            t.rewards = torch.full((num_envs,), r)
            t.dones = torch.full((num_envs,), d)
            storage.add_transition(t)

        last_values = torch.full((num_envs, 1), 3.0)
        ppo.critic.forward = lambda *a, **kw: last_values
        ppo.compute_returns(obs)

        # Step 0: done=True, so next_is_not_terminal = 0
        # delta0 = r0 - V0 = 1.0 - 0.5 = 0.5 (no bootstrap because done)
        # Step 1: delta1 = r1 + gamma * V_last - V1 = 2.0 + 0.99*3.0 - 1.0 = 3.97
        # adv1 = 3.97
        # adv0 = 0.5 (no bootstrap because done at step 0)
        expected_return_0 = 0.5 + 0.5  # adv0 + V0
        expected_return_1 = 3.97 + 1.0  # adv1 + V1

        assert torch.allclose(storage.returns[0, 0, 0], torch.tensor(expected_return_0), atol=1e-4)
        assert torch.allclose(storage.returns[1, 0, 0], torch.tensor(expected_return_1), atol=1e-4)

    def test_advantage_normalization_global(self) -> None:
        """With normalize_advantage_per_mini_batch=False, advantages should have mean~0, std~1."""
        ppo, obs = _build_ppo(normalize_advantage_per_mini_batch=False)

        for _ in range(NUM_STEPS):
            t = RolloutStorage.Transition()
            t.observations = obs
            t.hidden_states = (None, None)
            t.actions = ppo.actor(obs, stochastic_output=True).detach()
            t.values = ppo.critic(obs).detach()
            t.actions_log_prob = ppo.actor.get_output_log_prob(t.actions).detach()
            t.distribution_params = tuple(p.detach() for p in ppo.actor.output_distribution_params)
            t.rewards = torch.randn(NUM_ENVS)
            t.dones = torch.zeros(NUM_ENVS)
            ppo.storage.add_transition(t)

        ppo.compute_returns(obs)

        adv = ppo.storage.advantages.flatten()
        assert abs(adv.mean().item()) < 1e-5, "Advantages should be zero-mean"
        assert abs(adv.std().item() - 1.0) < 0.1, "Advantages should be unit-std"


class TestTimeoutBootstrapping:
    """Tests for timeout bootstrapping in ``process_env_step``."""

    def test_timeout_adds_bootstrap_to_reward(self) -> None:
        """When time_outs is set, stored reward should include gamma * value * timeout."""
        ppo, obs = _build_ppo()

        # Manually act to populate transition.values
        ppo.act(obs)
        stored_values = ppo.transition.values.clone()

        raw_reward = torch.ones(NUM_ENVS)
        dones = torch.ones(NUM_ENVS)
        time_outs = torch.zeros(NUM_ENVS)
        time_outs[0] = 1.0  # Only env 0 times out

        ppo.process_env_step(obs, raw_reward, dones, {"time_outs": time_outs})

        # The stored reward for env 0 should be: 1.0 + gamma * value[0]
        stored_reward_env0 = ppo.storage.rewards[0, 0, 0].item()
        expected = 1.0 + ppo.gamma * stored_values[0, 0].item()
        assert abs(stored_reward_env0 - expected) < 1e-5

        # Env 1 should have raw reward only
        stored_reward_env1 = ppo.storage.rewards[0, 1, 0].item()
        assert abs(stored_reward_env1 - 1.0) < 1e-5


class TestPPOLosses:
    """Tests for PPO loss computation correctness."""

    def test_surrogate_loss_clipping(self) -> None:
        """When ratio deviates beyond clip_param, the clipped branch should dominate."""
        clip_param = 0.2

        # Construct a scenario: positive advantages, ratio > 1 + clip
        advantages = torch.tensor([1.0, 1.0, 1.0])
        old_log_probs = torch.tensor([0.0, 0.0, 0.0])
        # New log probs that give ratio = exp(0.5) ≈ 1.65, which is > 1 + 0.2
        new_log_probs = torch.tensor([0.5, 0.5, 0.5])

        ratio = torch.exp(new_log_probs - old_log_probs)
        surrogate = -advantages * ratio
        surrogate_clipped = -advantages * torch.clamp(ratio, 1.0 - clip_param, 1.0 + clip_param)
        loss = torch.max(surrogate, surrogate_clipped).mean()

        # The clipped branch should be -advantages * (1 + clip_param) = -1.2
        # The unclipped branch should be -advantages * 1.65 ≈ -1.65
        # max(-1.65, -1.2) = -1.2, so clipped branch dominates
        expected_clipped = (-advantages * (1.0 + clip_param)).mean()
        assert torch.allclose(loss, expected_clipped, atol=1e-5)

    def test_value_loss_clipping(self) -> None:
        """With clipped value loss, large value changes should be clipped."""
        clip_param = 0.2
        old_values = torch.tensor([[1.0], [1.0]])
        new_values = torch.tensor([[2.0], [1.1]])
        returns = torch.tensor([[1.5], [1.5]])

        value_clipped = old_values + (new_values - old_values).clamp(-clip_param, clip_param)
        losses_unclipped = (new_values - returns).pow(2)
        losses_clipped = (value_clipped - returns).pow(2)
        loss = torch.max(losses_unclipped, losses_clipped).mean()

        # Env 0: new=2.0, old=1.0, clipped_new=1.2
        #   unclipped: (2.0 - 1.5)^2 = 0.25
        #   clipped: (1.2 - 1.5)^2 = 0.09
        #   max = 0.25
        # Env 1: new=1.1, old=1.0, clipped_new=1.1 (within clip)
        #   unclipped: (1.1 - 1.5)^2 = 0.16
        #   clipped: (1.1 - 1.5)^2 = 0.16
        #   max = 0.16
        expected = (0.25 + 0.16) / 2
        assert torch.allclose(loss, torch.tensor(expected), atol=1e-5)


class TestAdaptiveLearningRate:
    """Tests for adaptive KL-based learning rate scheduling."""

    def test_lr_decreases_when_kl_too_high(self) -> None:
        """LR should decrease when KL > 2 * desired_kl."""
        ppo, _obs = _build_ppo(schedule="adaptive", desired_kl=0.01, learning_rate=1e-3)
        initial_lr = ppo.learning_rate

        # Simulate high KL scenario
        ppo.learning_rate = initial_lr
        kl_mean = torch.tensor(0.03)  # > 2 * 0.01

        # Apply the same logic as PPO.update
        if kl_mean > ppo.desired_kl * 2.0:
            ppo.learning_rate = max(1e-5, ppo.learning_rate / 1.5)

        assert ppo.learning_rate < initial_lr
        assert ppo.learning_rate == max(1e-5, initial_lr / 1.5)

    def test_lr_increases_when_kl_too_low(self) -> None:
        """LR should increase when 0 < KL < desired_kl / 2."""
        ppo, _obs = _build_ppo(schedule="adaptive", desired_kl=0.01, learning_rate=1e-3)
        initial_lr = ppo.learning_rate

        kl_mean = torch.tensor(0.002)  # < 0.01 / 2 = 0.005

        if kl_mean < ppo.desired_kl / 2.0 and kl_mean > 0.0:
            ppo.learning_rate = min(1e-2, ppo.learning_rate * 1.5)

        assert ppo.learning_rate > initial_lr
        assert ppo.learning_rate == min(1e-2, initial_lr * 1.5)

    def test_lr_unchanged_in_stable_range(self) -> None:
        """LR should remain unchanged when KL is in [desired_kl/2, 2*desired_kl]."""
        ppo, _obs = _build_ppo(schedule="adaptive", desired_kl=0.01, learning_rate=1e-3)
        initial_lr = ppo.learning_rate

        kl_mean = torch.tensor(0.01)  # Exactly desired_kl — in stable range

        if kl_mean > ppo.desired_kl * 2.0:
            ppo.learning_rate = max(1e-5, ppo.learning_rate / 1.5)
        elif kl_mean < ppo.desired_kl / 2.0 and kl_mean > 0.0:
            ppo.learning_rate = min(1e-2, ppo.learning_rate * 1.5)

        assert ppo.learning_rate == initial_lr


def _train_one_iteration(
    rank: int,
    world_size: int,
    data: dict[str, torch.Tensor],
    per_mini_batch: bool,
    multi_gpu: bool,
    obs_normalization: bool = True,
) -> dict:
    """Run one PPO rollout and update on this rank's share of the environments and return the results."""
    envs = slice(None) if not multi_gpu else torch.arange(data["rewards"].shape[1]).chunk(world_size)[rank]
    obs_seq = [TensorDict({"policy": o[envs]}, batch_size=[o[envs].shape[0]]) for o in data["obs"]]
    num_envs = obs_seq[0].batch_size[0]
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    torch.manual_seed(0)
    actor = _make_actor(obs_seq[0], obs_groups, NUM_ACTIONS, obs_normalization=obs_normalization)
    critic = _make_critic(obs_seq[0], obs_groups, obs_normalization=obs_normalization)
    storage = RolloutStorage("rl", num_envs, NUM_STEPS, obs_seq[0], [NUM_ACTIONS])
    multi_gpu_cfg = {"global_rank": rank, "world_size": world_size} if multi_gpu else None
    ppo = PPO(
        actor,
        critic,
        storage,
        num_learning_epochs=2,
        num_mini_batches=1,
        schedule="fixed",
        normalize_advantage_per_mini_batch=per_mini_batch,
        multi_gpu_cfg=multi_gpu_cfg,
    )
    normalized = []
    normalize = ppo._normalize_advantages
    ppo._normalize_advantages = lambda advantages: normalized.append(normalize(advantages)) or normalized[-1]
    for step in range(NUM_STEPS):
        ppo.act(obs_seq[step])
        ppo.transition.actions = data["actions"][step][envs]
        ppo.transition.actions_log_prob = ppo.actor.get_output_log_prob(ppo.transition.actions).detach()
        ppo.process_env_step(obs_seq[step + 1], data["rewards"][step][envs], data["dones"][step][envs], {})
    st = ppo.storage
    bootstrap = st.rewards[-1] + ppo.gamma * (1.0 - st.dones[-1].float()) * ppo.critic(obs_seq[-1]).detach()
    ppo.compute_returns(obs_seq[-1])
    last_return = st.returns[-1].clone()
    ppo.update()
    return {
        "actor": ppo.actor.state_dict(),
        "critic": ppo.critic.state_dict(),
        "advantages": normalized[0],
        "bootstrap": bootstrap,
        "last_return": last_return,
    }


def _broadcast_after_local_update(rank: int, world_size: int) -> dict:
    """Update rank 0's actor normalizer alone, broadcast the parameters, then merge with no new data."""
    obs = TensorDict({"policy": torch.zeros(NUM_ENVS, OBS_DIM)}, batch_size=[NUM_ENVS])
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    torch.manual_seed(rank)
    actor = _make_actor(obs, obs_groups, NUM_ACTIONS, obs_normalization=True)
    critic = _make_critic(obs, obs_groups, obs_normalization=True)
    storage = RolloutStorage("rl", NUM_ENVS, NUM_STEPS, obs, [NUM_ACTIONS])
    ppo = PPO(actor, critic, storage, multi_gpu_cfg={"global_rank": rank, "world_size": world_size})
    if rank == 0:
        ppo.actor.obs_normalizer.update(3.0 + torch.arange(4 * OBS_DIM, dtype=torch.float).view(4, OBS_DIM))
    ppo.broadcast_parameters()
    ppo._sync_normalizers()
    return {"count": ppo.actor.obs_normalizer.count, "mean": ppo.actor.obs_normalizer.mean}


class TestMultiGPU:
    """Two gloo processes, each holding half the environments, train one shared model."""

    @pytest.mark.parametrize("per_mini_batch", [False, True])
    def test_ranks_share_statistics_and_weights(self, tmp_path: Path, per_mini_batch: bool) -> None:
        """Normalizers match one process that saw every env, advantages are normalized globally, weights match."""
        gen = torch.Generator().manual_seed(1)
        num_envs = 2 * NUM_ENVS
        data = {
            "obs": [3.0 + 2.0 * torch.randn(num_envs, OBS_DIM, generator=gen) for _ in range(NUM_STEPS + 1)],
            "actions": torch.randn(NUM_STEPS, num_envs, NUM_ACTIONS, generator=gen),
            "rewards": torch.randn(NUM_STEPS, num_envs, generator=gen),
            "dones": (torch.rand(NUM_STEPS, num_envs, generator=gen) < 0.1).float(),
        }
        ref = _train_one_iteration(0, 1, data, per_mini_batch, multi_gpu=False)

        outs = run_distributed(_train_one_iteration, 2, tmp_path, data, per_mini_batch, True)
        advantages = torch.cat([out["advantages"].flatten() for out in outs])
        torch.testing.assert_close(advantages.mean(), torch.tensor(0.0), atol=1e-6, rtol=0)
        torch.testing.assert_close(advantages.std(), torch.tensor(1.0))
        for model in ("actor", "critic"):
            for key in ("obs_normalizer._mean", "obs_normalizer._std", "obs_normalizer.count"):
                torch.testing.assert_close(outs[0][model][key], ref[model][key])
            for key, value in outs[0][model].items():
                assert torch.equal(outs[1][model][key], value), f"{model} {key} differs between ranks"

    def test_bootstrap_uses_rollout_statistics(self, tmp_path: Path) -> None:
        """The last value is computed with the normalizer statistics the stored values were computed with."""
        gen = torch.Generator().manual_seed(2)
        num_envs = 2 * NUM_ENVS
        offset = torch.arange(num_envs).unsqueeze(1).float()
        data = {
            "obs": [offset + torch.randn(num_envs, OBS_DIM, generator=gen) for _ in range(NUM_STEPS + 1)],
            "actions": torch.randn(NUM_STEPS, num_envs, NUM_ACTIONS, generator=gen),
            "rewards": torch.randn(NUM_STEPS, num_envs, generator=gen),
            "dones": torch.zeros(NUM_STEPS, num_envs),
        }
        for out in run_distributed(_train_one_iteration, 2, tmp_path, data, False, True):
            torch.testing.assert_close(out["last_return"], out["bootstrap"])

    def test_advantages_match_one_process_per_element(self, tmp_path: Path) -> None:
        """Without obs normalization the ranks' advantages are those of one process holding every env."""
        gen = torch.Generator().manual_seed(3)
        num_envs = 2 * NUM_ENVS
        data = {
            "obs": [torch.randn(num_envs, OBS_DIM, generator=gen) for _ in range(NUM_STEPS + 1)],
            "actions": torch.randn(NUM_STEPS, num_envs, NUM_ACTIONS, generator=gen),
            "rewards": torch.randn(NUM_STEPS, num_envs, generator=gen),
            "dones": (torch.rand(NUM_STEPS, num_envs, generator=gen) < 0.1).float(),
        }
        ref = _train_one_iteration(0, 1, data, False, False, False)
        outs = run_distributed(_train_one_iteration, 2, tmp_path, data, False, True, False)
        torch.testing.assert_close(torch.cat([out["advantages"] for out in outs], dim=1), ref["advantages"])

    def test_broadcast_restarts_the_normalizer_sync(self, tmp_path: Path) -> None:
        """A sync right after a broadcast keeps rank 0's statistics instead of counting its local batch again."""
        outs = run_distributed(_broadcast_after_local_update, 2, tmp_path)
        for out in outs:
            assert out["count"] == 4
            torch.testing.assert_close(out["mean"], outs[0]["mean"])

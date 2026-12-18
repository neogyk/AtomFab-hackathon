"""Masked PPO comparator with checkpoint save and load for fabrication.zip.

Wraps the starter's reference trainer (atomfab_gym.agents.reference.train_ppo):
sb3-contrib MaskablePPO with a MultiInputPolicy MLP on the full Gym observation
and the legal-action mask. Requires: python -m pip install -e ".[ppo]"
"""
from pathlib import Path

from atomfab_gym.agents.reference import ppo_settings, train_ppo


class PPOAgent:
    """Deterministic masked-PPO policy. Stateless, so evaluation needs no reset."""

    def __init__(self, model):
        self.model = model

    @classmethod
    def train(cls, env, *, steps, seed, **overrides):
        return cls(train_ppo(env, steps=steps, seed=seed, **overrides))

    def __call__(self, obs):
        action, _ = self.model.predict(obs, action_masks=obs["action_mask"].astype(bool), deterministic=True)
        return int(action)

    def save(self, path):
        self.model.save(Path(path))

    @classmethod
    def load(cls, path):
        from sb3_contrib import MaskablePPO
        return cls(MaskablePPO.load(Path(path), device="cpu"))

    @staticmethod
    def settings():
        return ppo_settings()

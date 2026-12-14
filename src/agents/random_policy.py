"""Rastgele politika: her karar anında 4 yeşil fazdan birini rastgele seçer.

Yalnızca sağlık kontrolü (şartname 2.4): kural tabanlıdan KÖTÜ çıkmak zorunda. Makaleye girmez.
"""
import numpy as np


class RandomController:
    """Rastgele politika: her karar anında rastgele bir yeşil faz (yalnızca doğrulama testi için)."""
    name = "rastgele"
    fixed_ts = False

    def __init__(self, seed: int = 0):
        self.seed = seed

    def params(self):
        return {"seed": self.seed}

    def reset(self, env):
        self.n = env.action_space.n
        self.rng = np.random.default_rng(self.seed)

    def act(self, obs, env):
        return int(self.rng.integers(self.n))

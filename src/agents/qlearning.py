"""Q-Learning (tablo tabanlı), NumPy ile sıfırdan.

Durum: (şu anki yeşil faz, minimum yeşil doldu mu, her fazın kuyruk seviyesi)
       Kuyruk seviyesi 4 gruptan biri: 0 boş, 1 az, 2 orta, 3 çok.
       Bu kavşakta 4 faz × 2 × 4^4 = 2048 durum.
Eylem: hangi yeşil faz yansın (SUMO-RL eylemi, 4 seçenek).
Öğrenme: Q[s, a] <- Q[s, a] + α · (r + γ · max_a' Q[s', a'] − Q[s, a])
Keşif: ε-açgözlü; ε olasılıkla rastgele eylem, yoksa Q değeri en yüksek eylem.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from agents.common import ObsLayout


class QLearningAgent:
    name = "q_learning"
    fixed_ts = False

    def __init__(self, alpha=0.1, gamma=0.95, bins=(0.02, 0.15, 0.40), seed=0):
        self.alpha = alpha        # öğrenme oranı
        self.gamma = gamma        # gelecekteki ödülün bugünkü değeri (5 sn'lik adım başına)
        self.bins = list(bins)    # kuyruk doluluğu sınırları: <0.02 boş, <0.15 az, <0.40 orta, üstü çok
        self.epsilon = 1.0
        self.training = True
        self.rng = np.random.default_rng(seed)
        self.Q = None             # ilk reset'te ortamın boyutlarına göre oluşturulur
        self.visits = None        # her durumun kaç kez görüldüğü (analiz için)

    def params(self):
        return {"alpha": self.alpha, "gamma": self.gamma, "kuyruk_sinirlari": self.bins,
                "epsilon": round(self.epsilon, 4), "durum_sayisi": None if self.Q is None else self.Q.shape[0]}

    # --- durum ---
    def reset(self, env):
        self.layout = ObsLayout(env)
        n_levels = len(self.bins) + 1
        n_states = self.layout.n_phases * 2 * n_levels ** self.layout.n_phases
        n_actions = env.action_space.n
        if self.Q is None:
            self.Q = np.zeros((n_states, n_actions))
            self.visits = np.zeros(n_states, dtype=np.int64)
        assert self.Q.shape == (n_states, n_actions), "Q tablosu bu kavşağa ait değil"

    def state(self, obs) -> int:
        """Gözlemi tek bir tam sayı durum numarasına çevirir."""
        L = self.layout
        levels = np.digitize(L.phase_queue(obs), self.bins)  # her faz için 0..3
        n_levels = len(self.bins) + 1
        s = L.phase(obs)
        s = s * 2 + L.min_green_done(obs)
        for lv in levels:
            s = s * n_levels + int(lv)
        return s

    # --- eylem ---
    def act(self, obs, env=None) -> int:
        s = self.state(obs)
        if self.training and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.Q.shape[1]))
        q = self.Q[s]
        return int(self.rng.choice(np.flatnonzero(q == q.max())))  # eşitlikte rastgele

    # --- öğrenme ---
    def learn(self, obs, action, reward, next_obs, done):
        if not self.training:
            return
        s, s2 = self.state(obs), self.state(next_obs)
        target = reward + (0.0 if done else self.gamma * self.Q[s2].max())
        self.Q[s, action] += self.alpha * (target - self.Q[s, action])
        self.visits[s] += 1

    # --- kaydet / yükle ---
    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, Q=self.Q, visits=self.visits)
        path.with_suffix(".json").write_text(json.dumps(
            {**self.params(), "rng": self.rng.bit_generator.state}), encoding="utf-8")

    def load(self, path: Path):
        d = np.load(path)
        self.Q, self.visits = d["Q"], d["visits"]
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        self.rng.bit_generator.state = meta["rng"]
        self.epsilon = meta["epsilon"]

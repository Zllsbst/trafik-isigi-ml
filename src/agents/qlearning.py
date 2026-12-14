"""Q-Learning (tablo tabanlı), NumPy ile sıfırdan.

Durum: (şu anki yeşil faz, minimum yeşil doldu mu, her fazın kuyruk seviyesi)
       Kuyruk seviyesi config.QL_N_LEVELS gruptan biri (3 seviye: 0 boş, 1 az, 2 çok). Eşikler elle
       seçilmedi: src/calibrate_obs.py eğitim tohumlarındaki kural tabanlı koşudan hesaplar
       (config.QL_BINS_FILE). Bu kavşakta 4 faz × 2 × 3^4 = 648 durum.
Eylem: hangi yeşil faz yansın (SUMO-RL eylemi, 4 seçenek).
Öğrenme: Q[s, a] <- Q[s, a] + α · (r + γ · max_a' Q[s', a'] − Q[s, a])
Keşif: ε-açgözlü; ε olasılıkla rastgele eylem, yoksa Q değeri en yüksek eylem.
"""
from __future__ import annotations

import json
from pathlib import Path

import config
import numpy as np

from agents.common import ObsLayout


class QLearningAgent:
    """Tablo tabanlı Q-Learning ajanı: gözlem -> (faz, en kısa yeşil bayrağı, faz kuyruk seviyeleri) durumu -> eylem."""
    name = "q_learning"
    fixed_ts = False

    def __init__(self, alpha=0.1, gamma=0.95, bins=None, seed=0):
        self.alpha = alpha        # öğrenme oranı
        self.gamma = gamma        # gelecekteki ödülün bugünkü değeri (5 sn'lik adım başına)
        if bins is None:          # kalibrasyon dosyasından (boş / az / orta / çok sınırları)
            bins = json.loads(config.QL_BINS_FILE.read_text(encoding="utf-8"))["esikler"]
        self.bins = list(bins)
        self.train_seed = seed    # bağımsız eğitim numarası (sonuç tablosunda "egitim_tohumu")
        self.epsilon = 1.0
        self.training = True
        self.rng = np.random.default_rng(seed)
        self.Q = None             # ilk reset'te ortamın boyutlarına göre oluşturulur
        self.visits = None        # her durumun kaç kez görüldüğü (analiz için)

    def params(self):
        return {"alpha": self.alpha, "gamma": self.gamma, "kuyruk_sinirlari": self.bins,
                "epsilon": round(self.epsilon, 4), "durum_sayisi": None if self.Q is None else self.Q.shape[0],
                "ziyaret_edilen_durum_orani": None if self.visits is None else round(self.visited_ratio(), 4),
                "egitim_tohumu": self.train_seed}

    def visited_ratio(self) -> float:
        """Tablonun ne kadarı kullanıldı: en az bir kez güncellenen durumların oranı."""
        return float((self.visits > 0).mean())

    # --- durum ---
    def reset(self, env):
        """Koşu başında gözlem yapısını ortamdan okur, Q tablosunu (yoksa) kurar."""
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
        """ε-açgözlü eylem seçer (testte ε = 0)."""
        s = self.state(obs)
        if self.training and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.Q.shape[1]))
        q = self.Q[s]
        return int(self.rng.choice(np.flatnonzero(q == q.max())))  # eşitlikte rastgele

    # --- öğrenme ---
    def learn(self, obs, action, reward, next_obs, terminal):
        """terminal yalnızca gerçek bir bitişte True olur. Süre dolması (kesilme) terminal değildir,
        o yüzden son geçişte de sonraki durumun değeri hedefe eklenir (bootstrap)."""
        if not self.training:
            return
        s, s2 = self.state(obs), self.state(next_obs)
        target = reward + (0.0 if terminal else self.gamma * self.Q[s2].max())
        self.Q[s, action] += self.alpha * (target - self.Q[s, action])
        self.visits[s] += 1

    # --- kaydet / yükle ---
    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, Q=self.Q, visits=self.visits)
        path.with_suffix(".json").write_text(json.dumps(
            {**self.params(), "rng": self.rng.bit_generator.state}), encoding="utf-8")

    def load(self, path: Path):
        """Q tablosunu ve ayarları .npz/.json dosyasından yükler."""
        d = np.load(path)
        self.Q, self.visits = d["Q"], d["visits"]
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        self.rng.bit_generator.state = meta["rng"]
        self.epsilon = meta["epsilon"]
        self.bins = meta["kuyruk_sinirlari"]
        self.train_seed = meta.get("egitim_tohumu", self.train_seed)

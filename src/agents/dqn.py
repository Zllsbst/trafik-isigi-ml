"""DQN (Deep Q-Network), PyTorch ile sıfırdan (hazır RL kütüphanesi yok).

Q-Learning ile aynı fikir, ama Q tablosu yerine küçük bir sinir ağı Q değerlerini tahmin eder.
Böylece gözlem gruplara ayrılmadan (21 sayının tamamı) doğrudan kullanılabilir.

Durum : SUMO-RL gözleminin tamamı (faz, min yeşil bayrağı, 8 şerit yoğunluğu, 8 şerit kuyruğu)
Eylem : hangi yeşil faz yansın (4 seçenek)
Ağ    : girdi (21) -> 64 -> 64 -> 4 Q değeri, ReLU
İki kararlılık hilesi:
  - Tekrar belleği (replay buffer): geçmiş adımlar saklanır, öğrenme rastgele seçilen küçük
    gruplarla (batch) yapılır. Art arda gelen, birbirine çok benzeyen adımlardan ezber yapılmaz.
  - Hedef ağ: hedef değer (r + γ · max Q) ayrı, ara sıra güncellenen bir kopya ağla hesaplanır.
    Böylece ağ kendi değişen tahminini kovalamaz.
"""
from __future__ import annotations

import random
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn

import config
from agents.common import ObsLayout

torch.set_num_threads(1)  # paralel koşularda süreçler birbirinin çekirdeğini kapmasın


class QNetwork(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class DQNAgent:
    """DQN ajanı: gözlem -> sinir ağı -> 4 eylemin değeri. Girdi 21 boyutlu gözlem, çıktı yeşil faz numarası."""
    name = "dqn"
    fixed_ts = False

    def __init__(self, gamma=0.95, lr=1e-3, buffer_size=50_000, batch_size=64,
                 learning_starts=1_000, target_update=500, hidden=64, seed=0, reward_scale=1.0,
                 eps_total_steps=None, eps_decay_frac=config.DQN_EPS_DECAY_FRAC):
        self.gamma = gamma                    # gelecekteki ödülün bugünkü değeri
        self.lr = lr                          # Adam öğrenme oranı
        self.buffer_size = buffer_size        # tekrar belleğinin kapasitesi (adım)
        self.batch_size = batch_size          # her güncellemede kullanılan adım sayısı
        self.learning_starts = learning_starts  # bu kadar adım birikmeden öğrenme başlamaz
        self.target_update = target_update    # hedef ağ kaç adımda bir kopyalanır
        self.hidden = hidden
        self.reward_scale = reward_scale      # ödül bu sayıya bölünür (büyük değerlerden korunmak için)
        # ε adım başına azalır: toplam adımların ilk eps_decay_frac kısmında 1.0 -> 0.05
        self.eps_total_steps = eps_total_steps
        self.eps_decay_frac = eps_decay_frac
        self.train_seed = seed
        self.epsilon = 1.0
        self.training = True
        self.steps = 0
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.buffer = deque(maxlen=buffer_size)
        self.q = None  # ilk reset'te ortamın boyutlarına göre kurulur

    def params(self):
        return {k: getattr(self, k) for k in ["gamma", "lr", "buffer_size", "batch_size",
                                                "learning_starts", "target_update", "hidden",
                                                "reward_scale", "eps_total_steps", "eps_decay_frac"]} | \
               {"epsilon": round(self.epsilon, 4), "adim": self.steps, "egitim_tohumu": self.train_seed}

    def _build(self, obs_dim, n_actions):
        """Ana ağı ve hedef ağı (gizli katman: self.hidden) ve Adam optimize ediciyi kurar; ağ çıktısı = eylem başına bir değer."""
        self.q = QNetwork(obs_dim, n_actions, self.hidden)
        self.q_target = QNetwork(obs_dim, n_actions, self.hidden)
        self.q_target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=self.lr)

    def reset(self, env):
        self.layout = ObsLayout(env)
        self.n_actions = env.action_space.n
        if self.q is None:
            self._build(self.layout.obs_dim, self.n_actions)

    # --- eylem ---
    def act(self, obs, env=None) -> int:
        if self.training and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        with torch.no_grad():
            q = self.q(torch.as_tensor(np.asarray(obs), dtype=torch.float32))
        return int(q.argmax())

    # --- öğrenme ---
    def learn(self, obs, action, reward, next_obs, terminal):
        """terminal yalnızca gerçek bitişte True; süre dolması kesilmedir, hedefte bootstrap yapılır."""
        if not self.training:
            return
        self.buffer.append((np.asarray(obs, dtype=np.float32), action, reward / self.reward_scale,
                            np.asarray(next_obs, dtype=np.float32), float(terminal)))
        self.steps += 1
        if self.eps_total_steps:  # adım başına doğrusal ε azalması
            frac = min(1.0, self.steps / (self.eps_decay_frac * self.eps_total_steps))
            self.epsilon = 1.0 + frac * (0.05 - 1.0)
        if len(self.buffer) < self.learning_starts:
            return

        batch = random.sample(self.buffer, self.batch_size)
        o, a, r, o2, d = map(np.array, zip(*batch))
        o, o2 = torch.as_tensor(o), torch.as_tensor(o2)
        a = torch.as_tensor(a, dtype=torch.int64)
        r = torch.as_tensor(r, dtype=torch.float32)
        d = torch.as_tensor(d, dtype=torch.float32)

        q_sa = self.q(o).gather(1, a.unsqueeze(1)).squeeze(1)          # seçilen eylemin tahmini
        with torch.no_grad():
            target = r + self.gamma * (1 - d) * self.q_target(o2).max(1).values  # hedef
        loss = nn.functional.smooth_l1_loss(q_sa, target)               # Huber kaybı
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()

        if self.steps % self.target_update == 0:
            self.q_target.load_state_dict(self.q.state_dict())

    # --- kaydet / yükle ---
    def save(self, path: Path, with_buffer: bool = True):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "q": self.q.state_dict(), "q_target": self.q_target.state_dict(),
            "opt": self.opt.state_dict(), "steps": self.steps, "epsilon": self.epsilon,
            "dims": (self.layout.obs_dim, self.n_actions), "params": self.params(),
            "buffer": list(self.buffer) if with_buffer else [],
            "rng": self.rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
            "py_rng": random.getstate(),
        }, path)

    def load(self, path: Path):
        """Kaydedilmiş modeli (ağ, hedef ağ, optimize edici, bellek, ε, adım, rastgele sayı durumu) .pt dosyasından yükler."""
        ck = torch.load(path, weights_only=False)
        self._build(*ck["dims"])
        self.n_actions = ck["dims"][1]
        self.q.load_state_dict(ck["q"])
        self.q_target.load_state_dict(ck["q_target"])
        self.opt.load_state_dict(ck["opt"])
        self.steps, self.epsilon = ck["steps"], ck["epsilon"]
        p = ck.get("params", {})
        self.reward_scale = p.get("reward_scale", self.reward_scale)
        self.eps_total_steps = p.get("eps_total_steps", self.eps_total_steps)
        self.train_seed = p.get("egitim_tohumu", self.train_seed)
        self.buffer = deque(ck["buffer"], maxlen=self.buffer_size)
        self.rng.bit_generator.state = ck["rng"]
        torch.set_rng_state(ck["torch_rng"])
        random.setstate(ck["py_rng"])

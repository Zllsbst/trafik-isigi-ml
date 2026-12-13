"""Q-Learning ve DQN'in ortak parçaları: gözlemin nasıl okunacağı."""
import numpy as np


class ObsLayout:
    """SUMO-RL gözleminin yapısı ve faz -> şerit eşlemesi.

    Gözlem = [faz one-hot (P), min_green bayrağı (1), yoğunluk (L), kuyruk (L)]
    P = yeşil faz sayısı, L = giriş şeridi sayısı. Hepsi ortamdan okunur (kavşaktan bağımsız).
    """

    def __init__(self, env):
        ts = env.traffic_signals[env.ts_ids[0]]
        self.ts = ts
        self.n_phases = ts.num_green_phases
        self.n_lanes = len(ts.lanes)
        self.obs_dim = self.n_phases + 1 + 2 * self.n_lanes
        self.queue_start = self.n_phases + 1 + self.n_lanes

        links = env.sumo.trafficlight.getControlledLinks(ts.id)
        lane_index = {lane: i for i, lane in enumerate(ts.lanes)}
        self.phase_lanes = np.zeros((self.n_phases, self.n_lanes))  # [p, i] = 1: i. şerit p fazında yeşil
        for p, phase in enumerate(ts.green_phases):
            for k, c in enumerate(phase.state):
                if c in "Gg" and links[k]:
                    self.phase_lanes[p, lane_index[links[k][0][0]]] = 1

    def phase(self, obs) -> int:
        return int(np.argmax(obs[:self.n_phases]))

    def min_green_done(self, obs) -> int:
        return int(obs[self.n_phases] > 0.5)

    def queues(self, obs) -> np.ndarray:
        return np.asarray(obs[self.queue_start:self.queue_start + self.n_lanes])

    def phase_queue(self, obs) -> np.ndarray:
        """Faz başına ortalama kuyruk doluluğu (o fazda yeşil alan şeritlerin ortalaması, 0–1)."""
        return (self.phase_lanes @ self.queues(obs)) / self.phase_lanes.sum(axis=1)


def linear_epsilon(episode: int, n_episodes: int, start=1.0, end=0.05, decay_frac=0.8) -> float:
    """ε, bölümlerin ilk %80'inde 1.0'dan 0.05'e doğrusal iner, sonra 0.05'te kalır."""
    frac = min(1.0, episode / max(1, decay_frac * n_episodes))
    return start + frac * (end - start)

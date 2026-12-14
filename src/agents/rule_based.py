"""Kural tabanlı kontrol: en uzun kuyruğu olan yöne yeşil yak.

Her 5 sn'de bir (SUMO-RL karar anı) şu kurallar sırayla uygulanır:
  1. Şu anki yeşil MIN_GREEN sn dolmadıysa: fazı koru (sık değişip sarıda vakit kaybetmemek için).
  2. Şu anki yeşil MAX_GREEN sn'yi geçtiyse ve başka bir fazda bekleyen varsa:
     o fazlardan kuyruğu en uzun olana geç (bir yönün hiç yeşil alamamasını önler).
  3. Diğer durumlarda: kuyruğu en uzun faza geç, ama yalnızca mevcut fazdan en az MARGIN fazla
     kuyruğu varsa (histerezis, sık değişimi önler). Eşitlikte ya da her yer boşsa fazı koru.
Ayarlar config.py'de: RULE_MIN_GREEN, RULE_MAX_GREEN, RULE_MARGIN.

"Kuyruk" yöntemin gözleminden okunur (SUMO-RL gözlemindeki şerit kuyruk değerleri, 0–1 arası doluluk).
Böylece S3 sensör arızasında bu yöntem de bozuk gözlemi görür, öğrenen yöntemlerle aynı koşulda olur.

Kavşaktan bağımsız: hangi şeridin hangi fazda yeşil yandığı ışığın kendi tanımından çıkarılır.
"""
import config
import numpy as np


class RuleBasedController:
    """Kural tabanlı kontrol: en uzun kuyruklu faza yeşil, en kısa/en uzun yeşil sınırlarıyla."""
    name = "kural_tabanli"
    fixed_ts = False

    def __init__(self, min_green: int = config.RULE_MIN_GREEN, max_green: int = config.RULE_MAX_GREEN,
                 margin: float = config.RULE_MARGIN):
        self.min_green = min_green  # sn
        self.max_green = max_green  # sn
        self.margin = margin        # histerezis eşiği (faz başına kuyruk doluluğu toplamı, 0–1 ölçeği)

    def params(self):
        return {"min_green": self.min_green, "max_green": self.max_green, "margin": self.margin}

    def reset(self, env):
        """Koşu başında: faz -> o fazda yeşil yanan şeritler eşlemesini kur."""
        self.ts = env.traffic_signals[env.ts_ids[0]]
        n_phases = self.ts.num_green_phases
        n_lanes = len(self.ts.lanes)
        # gözlem = [faz one-hot (n_phases), min_green bayrağı (1), yoğunluk (n_lanes), kuyruk (n_lanes)]
        self.queue_start = n_phases + 1 + n_lanes

        links = env.sumo.trafficlight.getControlledLinks(self.ts.id)  # link sırası -> [(giriş şeridi, çıkış, ara)]
        lane_index = {lane: i for i, lane in enumerate(self.ts.lanes)}
        # phase_lanes[p][i] = 1 ise i. şerit p fazında yeşil alır
        self.phase_lanes = np.zeros((n_phases, n_lanes))
        for p, phase in enumerate(self.ts.green_phases):
            for k, c in enumerate(phase.state):
                if c in "Gg" and links[k]:
                    self.phase_lanes[p, lane_index[links[k][0][0]]] = 1

    def act(self, obs, env):
        """Gözlemdeki faz kuyruklarına göre sonraki yeşil fazı döndürür."""
        queue = np.asarray(obs[self.queue_start:self.queue_start + self.phase_lanes.shape[1]])
        demand = self.phase_lanes @ queue      # faz başına toplam kuyruk
        current = self.ts.green_phase
        # Yeşil süresi (sarı dahil değil). time_since_last_phase_change sarıyı da sayar.
        green_time = self.ts.time_since_last_phase_change - self.ts.yellow_time

        # Kural 1: minimum yeşil
        if green_time < self.min_green:
            return current

        # Kural 2: maksimum yeşil (adalet)
        if green_time >= self.max_green:
            others = demand.copy()
            others[current] = -1
            if others.max() > 0:
                return int(others.argmax())
            return current

        # Kural 3: en uzun kuyruk
        best = int(demand.argmax())
        if demand[best] > demand[current] + self.margin:
            return best
        return current

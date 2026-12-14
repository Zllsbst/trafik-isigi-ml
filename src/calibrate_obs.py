"""Gözlem kalibrasyonu (şartname bölüm 4 ve 5): kutu eşikleri ve ödül ölçekleri veriden hesaplanır.

Kural tabanlı yöntem, EĞİTİM tohumları 1–3'te, normal talepte, her ödül tanımıyla koşar. Toplanan:
  - Q-Learning kutu eşikleri (config.QL_N_LEVELS seviye): faz başına kuyruk doluluğu
    (ObsLayout.phase_queue) dağılımından. Önce yüzdelikler denenir (4 seviyede 25/50/75). Değerlerin
    çoğu 0 ise "boş" kutusu tam 0 olur, diğer eşikler farklı değerler arası orta noktalardan, kutuları
    en dengeli dolduran (entropisi en büyük) seçimle alınır.
  - DQN ödül ölçeği: her ödül için adım başı |ödül| ortalaması (aynı mantık, her ödüle ayrı).
Çıktı: results/kalibrasyon/ql_kutu_esikleri.json, results/kalibrasyon/dqn_odul_olcegi.json
Çalıştırma: .\\.venv\\Scripts\\python.exe src\\calibrate_obs.py
"""
import itertools
import json

import config
import numpy as np
from agents.common import ObsLayout
from agents.rule_based import RuleBasedController

SEEDS = config.CALIB_SEEDS


class RecordingRule(RuleBasedController):
    """Kural tabanlı ile aynı karar verir; gördüğü gözlemleri ve aldığı ödülleri kaydeder."""

    def reset(self, env):
        super().reset(env)
        self.layout = ObsLayout(env)
        self.phase_q, self.rewards = [], []

    def learn(self, obs, action, reward, next_obs, terminal):
        self.phase_q.extend(self.layout.phase_queue(obs).tolist())
        self.rewards.append(reward)


def _job(args):
    """Kalibrasyon koşusu: kural tabanlı, eğitim tohumu, gözlem ve ödül kaydı."""
    from runner import run_episode
    reward, seed = args
    c = RecordingRule()
    run_episode(c, seed=seed, scenario=config.TRAIN_SCENARIO, reward=reward, save=False, tag="kalibrasyon")
    return reward, c.phase_q, c.rewards


if __name__ == "__main__":
    from multiprocessing import Pool
    jobs = [(r, s) for r in config.RL_REWARDS for s in SEEDS]
    with Pool(min(len(jobs), config.N_PROCESSES)) as pool:
        res = pool.map(_job, jobs)

    q = np.array([v for r, pq, _ in res if r == config.RL_REWARDS[0] for v in pq])
    n_lv = config.QL_N_LEVELS
    pct = np.percentile(q, [100 * i / n_lv for i in range(1, n_lv)])
    p25, p50, p75 = np.percentile(q, [25, 50, 75])
    if pct[0] > 0 and len(set(pct)) == len(pct):
        bins, kural = [float(x) for x in pct], "eşit aralıklı yüzdelikler"
    else:
        # Kuyruk değerleri kesikli (bir şeritte 1 araç ≈ 1/19). Yüzdelikler aynı değere düşebilir; bu yüzden
        # eşikler, sıfır olmayan değerlerin farklı değerleri arasındaki orta noktalardan seçilir:
        # birikimli oranı 1/3'ü ve 2/3'ü ilk geçen noktalar (kesin artan).
        # Değerler bu talepte yalnızca birkaç farklı değer alıyor (fazda 0–5 duran araç), yüzdelikler
        # çakışıyor. Eşikler farklı değerler arası orta noktalardan, 4 kutunun doluluğunu en dengeli
        # yapan (entropiyi en büyük yapan) çift olarak seçilir. "Boş" kutusu tam 0.
        u = np.unique(np.round(q[q > 0], 6))
        mids = (u[:-1] + u[1:]) / 2
        best, best_h = None, -1.0
        for combo in itertools.combinations(mids, n_lv - 2):
            b = [1e-9, *combo]
            p = np.bincount(np.digitize(q, b), minlength=n_lv) / len(q)
            h = -sum(x * np.log(x) for x in p if x > 0)
            if h > best_h:
                best, best_h = b, h
        bins = [float(x) for x in best]
        kural = (f"boş = 0; diğer eşikler farklı değerler arası orta noktalardan, {n_lv} kutuyu en dengeli "
                 "dolduran (entropisi en büyük) seçim")
    levels = np.digitize(q, bins)
    ql = {"esikler": bins, "seviye_sayisi": n_lv, "kural": kural, "tohumlar": SEEDS, "talep": "normal",
          "yuzdelikler_25_50_75": [float(p25), float(p50), float(p75)],
          "sifir_orani": float((q == 0).mean()),
          "kutu_dagilimi": [float((levels == i).mean()) for i in range(n_lv)], "ornek_sayisi": int(len(q)),
          "deger_dagilimi": {f"{v:.4f}": int(c) for v, c in zip(*np.unique(np.round(q, 4), return_counts=True))}}

    scale = {}
    for r in config.RL_REWARDS:
        vals = np.array([v for rr, _, rw in res if rr == r for v in rw])
        scale[r] = {"talep": config.TRAIN_DEMAND, "tohumlar": SEEDS,
                    "olcek": float(np.mean(np.abs(vals))), "ortalama": float(vals.mean()),
                    "std": float(vals.std()), "min": float(vals.min()), "max": float(vals.max())}

    out = config.QL_BINS_FILE.parent
    out.mkdir(parents=True, exist_ok=True)
    if config.TRAIN_SUFFIX:  # yoğun talep ek deneyi: yalnızca DQN ödül ölçeği yazılır, Q-Learning eğitilmiyor
        print("talep", config.TRAIN_DEMAND, "- Q-Learning kutu eşikleri yazılmadı")
    else:
        config.QL_BINS_FILE.write_text(json.dumps(ql, ensure_ascii=False, indent=1), encoding="utf-8")
    config.DQN_REWARD_SCALE_FILE.write_text(json.dumps(scale, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Q-Learning kutu eşikleri:", json.dumps(ql, ensure_ascii=False))
    print("DQN ödül ölçekleri:", json.dumps(scale, ensure_ascii=False))

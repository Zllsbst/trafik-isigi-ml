"""Ek analiz (sonuçlar görüldükten sonra, 2026-12-14): eğitilmiş modellerin DAVRANIŞINI kaydeden izleme koşuları.

Yeni eğitim yok, modeller değişmez. Koşular save=False ile yapılır: results/runs ve summary_all.csv'ye
hiçbir şey yazılmaz. Koşucu (runner.run_episode) aynen kullanılır; kontrolcü bir "izleyici" ile sarılır:
  - her simülasyon saniyesinde yanan yeşil fazın numarası (sarı/kırmızıda -1)
  - her karar adımında (5 sn) yöntemin seçtiği eylem, uygulanan eylem (en uzun yeşil sınırı sonrası),
    sistemdeki duran araç sayısı
Çıktılar: results/tani/izler/<senaryo>__<yontem>__<odul>__e<egitim>__<tohum>__{saniye,adim}.csv
          results/tani/satirlar.csv (koşuların ölçüt satırları; summary_all ile tutarlılık kontrolü için)

Koşu kümesi:
  S1_yogunluk : DQN basınç, eğitim tohumu 1–5            (madde 2)
  S3_k8       : DQN 3 ödül × 5 tohum + kural tabanlı      (madde 3)
  S0_normal   : bütün yöntemler (test_all.build_controllers) (madde 3 karşılaştırma, madde 4)
Çalıştırma: .\\.venv\\Scripts\\python.exe src\\tani_izleme.py
"""
import time
from datetime import datetime
from multiprocessing import Pool

import config
import pandas as pd
from runner import _safe_job
from test_all import METHODS, build_controllers

IZ_DIR = config.RESULTS_DIR / "tani" / "izler"


class Izleyici:
    """Kontrolcüyü değiştirmeden sarar; yalnızca kayıt tutar."""

    def __init__(self, inner, reward, scenario, seed):
        self.inner = inner
        self.name = inner.name
        self.fixed_ts = inner.fixed_ts
        if getattr(inner, "train_seed", None) is not None:
            self.train_seed = inner.train_seed
        e = getattr(inner, "train_seed", None)
        self.key = f"{scenario}__{inner.name}__{reward}__e{'-' if e is None else e}__{seed}"
        self.last_chosen = None

    def params(self):
        return self.inner.params()

    def act(self, obs, env):
        a = self.inner.act(obs, env)
        self.last_chosen = int(a)
        return a

    def reset(self, env):
        """Ortamın adım fonksiyonlarını kayıt için sarar (davranış değişmez)."""
        self.inner.reset(env)
        ts = env.ts_ids[0]
        tsig = env.traffic_signals[ts]
        if hasattr(tsig, "green_phases"):
            green_idx = {p.state: i for i, p in enumerate(tsig.green_phases)}
        else:  # sabit program (fixed_ts): yeşil fazlar ışığın kendi programından, sırasıyla
            ph = env.sumo.trafficlight.getAllProgramLogics(ts)[0].phases
            yes = [p.state for p in ph if "y" not in p.state.lower() and any(c in "Gg" for c in p.state)]
            green_idx = {st: i for i, st in enumerate(dict.fromkeys(yes))}
        sec, steps = [], []
        conn = env.sumo

        orig_tick = env._sumo_step  # runner'ın kırmızı süre sayacını da içerir

        def tick():
            orig_tick()
            st = conn.trafficlight.getRedYellowGreenState(ts)
            sec.append((conn.simulation.getTime(), green_idx.get(st, -1)))

        env._sumo_step = tick
        orig_step = env.step

        def step(action):
            onceki = tsig.green_phase
            out = orig_step(action)
            info = out[4]
            steps.append((info["step"], onceki, self.last_chosen, int(action), info["system_total_stopped"]))
            return out

        env.step = step
        orig_close = env.close

        def close():
            orig_close()
            IZ_DIR.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(sec, columns=["t", "yesil_faz"]).to_csv(IZ_DIR / f"{self.key}__saniye.csv", index=False)
            pd.DataFrame(steps, columns=["t", "onceki_faz", "secilen", "uygulanan", "duran_arac"]).to_csv(
                IZ_DIR / f"{self.key}__adim.csv", index=False)

        env.close = close


def jobs():
    """İzleme koşularının listesi: S1 DQN basınç, S3 k=8 DQN + kural, S0 bütün yöntemler."""
    ctrl = build_controllers(METHODS)
    out = []
    for key, c, r in ctrl:
        if key == "dqn" and r == "basinc":
            out += [(c, r, "S1_yogunluk", s) for s in config.TEST_SEEDS]
    for key, c, r in ctrl:
        if key in ("dqn", "kural"):
            out += [(c, r, "S3_k8", s) for s in config.TEST_SEEDS]
    for key, c, r in ctrl:
        out += [(c, r, "S0_normal", s) for s in config.TEST_SEEDS]
    return [(Izleyici(c, r, sc, s), {"seed": s, "scenario": sc, "reward": r, "save": False})
            for c, r, sc, s in out]


if __name__ == "__main__":
    import sys
    J = jobs()
    if len(sys.argv) > 1:  # yalnızca adı verilen yöntemler (örn. hata veren koşuları yeniden almak için)
        J = [j for j in J if j[0].name in sys.argv[1:]]
    print(f"{len(J)} izleme koşusu", flush=True)
    t0 = time.perf_counter()
    rows = []
    with Pool(config.N_PROCESSES) as pool:
        for i, row in enumerate(pool.imap_unordered(_safe_job, J, chunksize=1), 1):
            if row:
                rows.append(row)
            if i % 25 == 0 or i == len(J):
                print(f"[{datetime.now():%H:%M:%S}] {i}/{len(J)}", flush=True)
    out = config.RESULTS_DIR / "tani" / "satirlar.csv"
    new = pd.DataFrame(rows)
    if len(sys.argv) > 1 and out.exists():  # eklemeli: önceki satırları koru, aynı koşuyu yenisiyle değiştir
        old = pd.read_csv(out)
        old = old[~old.yontem.isin(new.yontem.unique())]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(out, index=False)
    print(f"bitti: {(time.perf_counter() - t0) / 60:.1f} dk, {len(rows)} satır, hata {len(J) - len(rows)}", flush=True)

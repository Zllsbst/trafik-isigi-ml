"""Bütün yöntemleri test tohumlarıyla (101–110) koşturur. Deney matrisi: şartname bölüm 8.

  - 10 yapılandırma (sabit, Webster, kural, GA, Q-Learning × 3 ödül, DQN × 3 ödül)
    × {S0_normal, S1_yogunluk, S2_tek_kol} × 10 tohum.
  - S3 sensör arızası (k = 1, 2, 3, 4, 6, 8 şerit ve kol karartması): yalnızca sensör kullanan yöntemler (kural, Q-Learning, DQN).
    Sabit / Webster / GA'nın S3 satırları S0_normal'den kopyalanır (runner.collect_summary).
  - Q-Learning ve DQN'de her ödül için her bağımsız eğitim tohumunun modeli ayrı test edilir
    (sonuç tablosunda egitim_tohumu sütunu).
  - Rastgele politika yalnızca sağlık kontrolüdür (--methods rastgele ile ayrıca koşulur).
Eğitilmiş modeller results/models altında olmalı. Bulunamayan model atlanır ve ekrana/loga yazılır.
Test sırasında öğrenme kapalıdır (ε = 0, learn çağrısı bir şey yapmaz).

Çalıştırma (proje kökünden):
    .\\.venv\\Scripts\\python.exe src\\test_all.py                       # bütün matris
    .\\.venv\\Scripts\\python.exe src\\test_all.py --methods qlearning --scenarios S0_normal
    ... --resume      sonucu zaten olan koşuları atla
Çıktı: results/runs/*.json, results/timeseries/*.csv, results/summary_all.csv
"""
import argparse
import json
import time

import config
from datetime import datetime
from multiprocessing import Pool

from runner import _safe_job, collect_summary, run_done

METHODS = ["sabit", "webster", "kural", "ga", "qlearning", "dqn"]
SENSOR_METHODS = {"kural", "qlearning", "dqn", "rastgele"}
KISA = {"qlearning": "q", "dqn": "dqn"}


def build_controllers(methods):
    """[(yöntem anahtarı, kontrolcü, ödül adı), ...]"""
    out = []
    if "sabit" in methods:
        from agents.fixed_time import FixedTimeController
        out.append(("sabit", FixedTimeController(), "-"))
    if "webster" in methods:
        p = config.MODELS_DIR / "webster_normal.json"
        if p.exists():
            from agents.ga import GAFixedController
            out.append(("webster", GAFixedController(
                json.loads(p.read_text(encoding="utf-8"))["yesil_sureler_sn"], name="webster"), "-"))
        else:
            print("ATLANDI: Webster programı yok", p, flush=True)
    if "kural" in methods:
        from agents.rule_based import RuleBasedController
        out.append(("kural", RuleBasedController(), "-"))
    if "rastgele" in methods:
        from agents.random_policy import RandomController
        out.append(("rastgele", RandomController(seed=0), "-"))
    if "ga" in methods:
        p = config.MODELS_DIR / "ga_best.json"
        if p.exists():
            from agents.ga import GAFixedController
            out.append(("ga", GAFixedController(json.loads(p.read_text(encoding="utf-8"))["en_iyi_birey"]), "-"))
        else:
            print("ATLANDI: GA modeli yok", p, flush=True)
    for algo in ("qlearning", "dqn"):
        if algo not in methods:
            continue
        for reward in config.RL_REWARDS:
            for seed in config.RL_AGENT_SEEDS:
                ext = ".npz" if algo == "qlearning" else ".pt"
                p = config.MODELS_DIR / f"{KISA[algo]}_{reward}_{seed}{ext}"
                st = config.MODELS_DIR / f"{KISA[algo]}_{reward}_{seed}_egitim_durumu.json"
                if not p.exists() or not st.exists():
                    print("ATLANDI: model yok", p, flush=True)
                    continue
                d = json.loads(st.read_text(encoding="utf-8"))
                if d["bolum"] < d["toplam_bolum"]:
                    print(f"UYARI: {p.name} eğitimi bitmemiş ({d['bolum']}/{d['toplam_bolum']} bölüm), "
                          "yine de test ediliyor", flush=True)
                if algo == "qlearning":
                    from agents.qlearning import QLearningAgent
                    agent = QLearningAgent(seed=seed)
                else:
                    from agents.dqn import DQNAgent
                    agent = DQNAgent(seed=seed)
                agent.load(p)
                agent.training, agent.epsilon = False, 0.0
                if hasattr(agent, "buffer"):
                    agent.buffer.clear()  # testte gerekmez; süreçlere taşınan veriyi küçültür
                out.append((algo, agent, reward))
    return out


YOGUN_SEEDS = config.YOGUN_DQN_SEEDS  # yoğun talepte eğitilen DQN tohumları (ek deney)


def build_heavy_controllers():
    """Ek deney: yoğun talepte eğitilmiş / hesaplanmış GA, Webster ve DQN (3 ödül × 3 tohum).
    Adları "_yogun" ile biter; yalnızca S0_yogun'da test edilir."""
    from agents.ga import GAFixedController
    out = []
    for fname, key, name in [("webster_yogun.json", "yesil_sureler_sn", "webster_yogun"),
                             ("ga_yogun_best.json", "en_iyi_birey", "genetik_algoritma_yogun")]:
        p = config.MODELS_DIR / fname
        if p.exists():
            out.append((name, GAFixedController(json.loads(p.read_text(encoding="utf-8"))[key], name=name), "-"))
        else:
            print("ATLANDI: yok", p, flush=True)
    from agents.dqn import DQNAgent
    for reward in config.RL_REWARDS:
        for seed in YOGUN_SEEDS:
            p = config.MODELS_DIR / f"dqn_yogun_{reward}_{seed}.pt"
            st = config.MODELS_DIR / f"dqn_yogun_{reward}_{seed}_egitim_durumu.json"
            if not p.exists() or not st.exists():
                print("ATLANDI: model yok", p, flush=True)
                continue
            agent = DQNAgent(seed=seed)
            agent.load(p)
            agent.name = "dqn_yogun"
            agent.training, agent.epsilon = False, 0.0
            agent.buffer.clear()
            out.append(("dqn_yogun", agent, reward))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS + ["rastgele"])
    ap.add_argument("--scenarios", nargs="+", default=config.TEST_SCENARIOS_ALL + config.TEST_SCENARIOS_SENSOR,
                    choices=list(config.SCENARIOS))
    ap.add_argument("--seeds", nargs="+", type=int, default=config.TEST_SEEDS)
    ap.add_argument("--resume", action="store_true", help="sonucu zaten olan koşuları atla")
    ap.add_argument("--processes", type=int, default=config.N_PROCESSES)
    ap.add_argument("--yogun-egitimli", action="store_true",
                    help="yalnızca yoğun talepte eğitilmiş GA/Webster/DQN'i S0_yogun'da test et (ek deney)")
    args = ap.parse_args()

    if args.yogun_egitimli:
        controllers, args.scenarios = build_heavy_controllers(), ["S0_yogun"]
    else:
        controllers = build_controllers(args.methods)
    jobs = []
    for key, c, r in controllers:
        for sc in args.scenarios:
            if sc in config.TEST_SCENARIOS_SENSOR and key not in SENSOR_METHODS:
                continue  # S0'dan kopyalanacak
            for s in args.seeds:
                kw = {"seed": s, "scenario": sc, "reward": r}
                if args.resume and run_done(c, **kw):
                    continue
                jobs.append((c, kw))
    print(f"{len(jobs)} koşu ({len(controllers)} yapılandırma), tahmini ~{len(jobs) / 0.28 / 60:.0f} dk", flush=True)
    t0 = time.perf_counter()
    if jobs:
        rows = []
        with Pool(min(args.processes, len(jobs))) as pool:
            for i, row in enumerate(pool.imap_unordered(_safe_job, jobs, chunksize=1), 1):
                rows.append(row)
                d = (f"{row['senaryo']} {row['yontem']} {row['odul']} e{row['egitim_tohumu']} tohum {row['tohum']} "
                     f"bekleme {row['ort_toplam_bekleme_sn']:.1f} sn") if row else "HATA (kosu_hatalari.log)"
                print(f"[{datetime.now():%H:%M:%S}] test bitti: {d} (tamamlanan {i}/{len(jobs)})", flush=True)
        n_err = sum(r is None for r in rows)
        if n_err:
            print(f"UYARI: {n_err} koşu hata verdi, results/logs/kosu_hatalari.log", flush=True)
    df = collect_summary()
    print(f"bitti: {(time.perf_counter() - t0) / 60:.1f} dk, summary_all.csv {len(df)} satır", flush=True)
    if len(df):
        print(df.groupby(["senaryo", "yontem", "odul"])["ort_toplam_bekleme_sn"].agg(["mean", "std", "count"]).round(2))

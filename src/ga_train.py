"""GA eğitimi: en iyi yeşil süreleri eğitim tohumlarıyla (config.GA_FITNESS_SEEDS) arar.

Çalıştırma (proje kökünden):
    .\\.venv\\Scripts\\python.exe src\\ga_train.py              # tam koşu (popülasyon 20, nesil 30)
    .\\.venv\\Scripts\\python.exe src\\ga_train.py --resume     # yarıda kalan koşuya devam
    .\\.venv\\Scripts\\python.exe src\\ga_train.py --smoke      # duman testi: 4 birey, 1 nesil, 1 tohum

Çıktılar:
    results/models/ga_checkpoint.json   her nesilden sonra (devam etmek için)
    results/models/ga_best.json         en iyi birey ve uygunluğu
    results/ga_history.csv              nesil başına en iyi / ortalama (yakınsama grafiği için)
    results/logs/ga_train.log           log
"""
import argparse
import json
import time
from datetime import datetime
from multiprocessing import Pool

import config
import pandas as pd
from agents.ga import GAFixedController, GeneticAlgorithm, read_green_durations
from runner import _job, git_commit

FITNESS_METRIC = "ort_toplam_bekleme_sn"  # ana ölçüt: bekleme + girişte bekleme, bütün araçlar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pop", type=int, default=20)
    ap.add_argument("--gen", type=int, default=30)
    ap.add_argument("--processes", type=int, default=config.N_PROCESSES)
    args = ap.parse_args()

    seeds = config.GA_FITNESS_SEEDS
    tag = "ga"
    if args.smoke:
        args.pop, args.gen, seeds, tag = 4, 1, seeds[:1], "ga_duman"

    models = config.MODELS_DIR
    logs = config.RESULTS_DIR / "logs"
    models.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    ckpt = models / f"{tag}_checkpoint.json"
    logf = open(logs / f"{tag}_train.log", "a", encoding="utf-8")

    def log(msg):
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    original = read_green_durations(config.NET_FILE, config.TS_ID)
    ga = GeneticAlgorithm(n_genes=len(original), pop_size=args.pop, generations=args.gen,
                          seed=config.GA_RNG_SEED, initial=original)
    if args.resume and ckpt.exists():
        ga.load(ckpt)
        log(f"checkpoint yüklendi, nesil {ga.generation}'dan devam")
    log(f"başlangıç programı {original}, uygunluk tohumları {seeds}, ayarlar {ga.params()}")

    with Pool(args.processes) as pool:
        def fitness_fn(individuals):
            """Her birey x her tohum bir simülasyon; uygunluk = tohumlar üzerinden ortalama."""
            jobs = [(GAFixedController(ind, name="ga_birey"),
                     {"seed": s, "save": False, "tag": "-".join(map(str, ind))})
                    for ind in individuals for s in seeds]
            rows = pool.map(_job, jobs)
            n = len(seeds)
            return [sum(r[FITNESS_METRIC] for r in rows[i * n:(i + 1) * n]) / n
                    for i in range(len(individuals))]

        t0 = time.perf_counter()
        best, best_fit = ga.run(fitness_fn, checkpoint=ckpt, log=log)
        total = time.perf_counter() - t0

    log(f"BİTTİ: en iyi birey {best}, uygunluk {best_fit:.2f} sn, süre {total / 60:.1f} dk, "
        f"simüle edilen farklı birey {len(ga.cache)}")
    out = {
        "en_iyi_birey": best, "uygunluk": best_fit, "olcut": FITNESS_METRIC,
        "baslangic_programi": original, "uygunluk_tohumlari": seeds,
        "ayarlar": ga.params(), "farkli_birey_sayisi": len(ga.cache),
        "tarih": datetime.now().isoformat(timespec="seconds"), "git_commit": git_commit(),
        "sure_dk": round(total / 60, 1),
    }
    (models / f"{tag}_best.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.DataFrame(ga.history).to_csv(config.RESULTS_DIR / f"{tag}_history.csv", index=False)


if __name__ == "__main__":
    main()

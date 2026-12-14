"""GA eğitimi: en iyi yeşil süreleri eğitim tohumlarıyla (config.GA_FITNESS_SEEDS) arar.

Çalıştırma (proje kökünden):
    .\\.venv\\Scripts\\python.exe src\\ga_train.py              # tam koşu (popülasyon 20, nesil 30)
    .\\.venv\\Scripts\\python.exe src\\ga_train.py --resume     # yarıda kalan koşuya devam
    .\\.venv\\Scripts\\python.exe src\\ga_train.py --smoke      # duman testi: 4 birey, 1 nesil, 1 tohum

Çıktılar:
    results/models/ga_checkpoint.json   her nesilden sonra (devam etmek için)
    results/models/ga_best.json         en iyi birey ve uygunluğu
    results/ga_yakinsama.csv            nesil başına en iyi / ortalama (yakınsama grafiği için)
    results/logs/ga_train.log           log
"""
import argparse
import json
import time
from datetime import datetime
from multiprocessing import Pool

import config
import numpy as np
import pandas as pd
from agents.ga import GAFixedController, GeneticAlgorithm, read_green_durations
from runner import _job, git_commit

FITNESS_METRIC = "ort_toplam_bekleme_sn"  # ana ölçüt: bekleme + girişte bekleme, bütün araçlar


def main():
    """GA eğitimini komut satırı ayarlarıyla koşturur ve en iyi programı results/models'a yazar."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--hizli", action="store_true", help="hızlı mod: popülasyon 16, nesil 20")
    ap.add_argument("--pop", type=int, default=None)
    ap.add_argument("--gen", type=int, default=None)
    ap.add_argument("--processes", type=int, default=config.N_PROCESSES)
    args = ap.parse_args()

    mode = config.GA_FAST if args.hizli else config.GA_FULL
    pop_given, gen_given = args.pop, args.gen
    args.pop = args.pop or mode["pop"]
    args.gen = args.gen or mode["gen"]
    seeds = config.GA_FIT_SEEDS
    assert set(seeds).isdisjoint(config.TEST_SEEDS), "GA uygunluk tohumları test tohumlarıyla kesişmemeli"
    tag = "ga" + config.TRAIN_SUFFIX
    if args.smoke:
        # duman testi: küçük popülasyon, 1 tohum; --pop / --gen verilirse onlar kullanılır
        args.pop, args.gen, seeds, tag = pop_given or 4, gen_given or 1, seeds[:1], tag + "_duman"

    models = config.MODELS_DIR
    logs = config.RESULTS_DIR / "logs"
    models.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    ckpt = models / f"{tag}_checkpoint.json"
    best_file = models / f"{tag}_best.json"
    if args.resume and best_file.exists() and not ckpt.exists():
        # Ara checkpoint temizlikte silindi; bitmiş GA'yı yeniden koşup sonucun üzerine yazma.
        print(f"{best_file.name} var, GA zaten bitmiş; atlanıyor (yeniden koşmak için dosyayı taşı)", flush=True)
        return
    logf = open(logs / f"{tag}_train.log", "a", encoding="utf-8")

    def log(msg):
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    original = read_green_durations(config.NET_FILE, config.TS_ID)
    webster_file = config.MODELS_DIR / f"webster_{config.TRAIN_DEMAND}.json"
    if not webster_file.exists():
        raise SystemExit(f"Önce Webster programını hesapla: src\\webster.py --talep {config.TRAIN_DEMAND}")
    webster = json.loads(webster_file.read_text(encoding="utf-8"))["yesil_sureler_sn"]
    ga = GeneticAlgorithm(n_genes=len(original), low=config.MIN_GREEN, high=config.MAX_GREEN,
                          pop_size=args.pop, generations=args.gen,
                          seed=config.GA_RNG_SEED, initial=[original, webster],
                          mutation_rate=config.GA_MUTATION_RATE)
    if args.resume and ckpt.exists():
        ga.load(ckpt)
        log(f"checkpoint yüklendi, nesil {ga.generation}'dan devam")
    log(f"mod {'hızlı' if args.hizli else 'tam'}; başlangıçta sabit {original} ve Webster {webster}; "
        f"uygunluk tohumları {seeds}, talep '{config.TRAIN_DEMAND}' (ölçek {config.DEMAND_SCALES[config.TRAIN_DEMAND]}); "
        f"ayarlar {ga.params()}")

    with Pool(args.processes) as pool:
        def fitness_fn(individuals):
            """Her birey x her tohum bir simülasyon; uygunluk = tohumlar üzerinden ortalama."""
            jobs = [(GAFixedController(ind, name="ga_birey"),
                     {"seed": s, "scenario": config.TRAIN_SCENARIO, "save": False, "tag": "-".join(map(str, ind))})
                    for ind in individuals for s in seeds]
            rows = pool.map(_job, jobs)
            n = len(seeds)
            return [sum(r[FITNESS_METRIC] for r in rows[i * n:(i + 1) * n]) / n
                    for i in range(len(individuals))]

        t0 = time.perf_counter()
        best, best_fit = ga.run(fitness_fn, checkpoint=ckpt, log=log,
                                history_csv=config.RESULTS_DIR / f"{tag}_yakinsama.csv")
        total = time.perf_counter() - t0

    log(f"BİTTİ: en iyi birey {best}, uygunluk {best_fit:.2f} sn, süre {total / 60:.1f} dk, "
        f"simüle edilen farklı birey {len(ga.cache)}")
    # Şartname 3 testleri: (a) en iyi uygunluk nesiller boyunca artmamalı (elitizm)
    bests = [h["en_iyi"] for h in ga.history]
    if any(b2 > b1 + 1e-9 for b1, b2 in zip(bests, bests[1:])):
        log("UYARI: en iyi uygunluk bir nesilde arttı (elitizm bozuk olabilir)")
    # (b) en iyi birey sabit ya da Webster programından kötüyse açıkça logla
    for ad, ind in (("sabit", original), ("Webster", webster)):
        f = ga.cache.get(tuple(int(g) for g in np.clip(ind, ga.low, ga.high)))
        if f is not None and best_fit > f:
            log(f"UYARI: GA en iyisi ({best_fit:.2f}) {ad} programından ({f:.2f}) kötü")
        elif f is not None:
            log(f"GA en iyisi {ad} programından iyi ya da eşit: {best_fit:.2f} <= {f:.2f}")
    out = {
        "en_iyi_birey": best, "uygunluk": best_fit, "olcut": FITNESS_METRIC,
        "baslangic_programi": original, "webster_programi": webster, "uygunluk_tohumlari": seeds,
        "mod": "hizli" if args.hizli else "tam", "talep": config.TRAIN_DEMAND,
        "ayarlar": ga.params(), "farkli_birey_sayisi": len(ga.cache),
        "tarih": datetime.now().isoformat(timespec="seconds"), "git_commit": git_commit(),
        "sure_dk": round(total / 60, 1),
    }
    best_file.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.DataFrame(ga.history).to_csv(config.RESULTS_DIR / f"{tag}_yakinsama.csv", index=False)


if __name__ == "__main__":
    main()

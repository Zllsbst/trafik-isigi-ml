"""GA'nın bulduğu en iyi programı test tohumlarında (101–110) ve bütün senaryolarda koşturur.

Önce `src\\ga_train.py` bitmiş olmalı (results/models/ga_best.json).
Çalıştırma: .\\.venv\\Scripts\\python.exe src\\ga_test.py [--scenarios S0_normal S1_yogunluk ...]
"""
import argparse
import json

import config
from agents.ga import GAFixedController
from runner import collect_summary, run_many

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="+", default=list(config.SCENARIOS))
    args = ap.parse_args()

    best = json.loads((config.MODELS_DIR / "ga_best.json").read_text(encoding="utf-8"))
    durations = best["en_iyi_birey"]
    print("GA en iyi program:", durations, "uygunluk (eğitim):", round(best["uygunluk"], 2))

    jobs = [(GAFixedController(durations), {"seed": s, "scenario": sc})
            for sc in args.scenarios for s in config.TEST_SEEDS]
    run_many(jobs)
    df = collect_summary()
    print(df[df.yontem == "genetik_algoritma"].groupby("senaryo")[
        ["ort_toplam_bekleme_sn", "gecen_arac", "giremeyen_arac", "ort_duran_arac"]].mean().round(2))

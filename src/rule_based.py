"""Kural tabanlı yöntemin test sonucu: 10 test tohumu (101–110), ortak koşucu ile.

Çalıştırma (proje kökünden):
    .\\.venv\\Scripts\\python.exe src\\rule_based.py
Çıktı: results/runs/*.json, results/summary_all.csv
"""
import config
from agents.rule_based import RuleBasedController
from runner import collect_summary, run_many

if __name__ == "__main__":
    jobs = [(RuleBasedController(), {"seed": s}) for s in config.TEST_SEEDS]
    run_many(jobs)
    df = collect_summary()
    df = df[df.yontem == "kural_tabanli"]
    cols = ["tohum", "gecen_arac", "bitmeyen_arac", "giremeyen_arac", "ort_bekleme_sn",
            "ort_toplam_bekleme_sn", "ort_giris_gecikmesi_sn", "ort_duran_arac",
            "kol_bekleme_farki_sn", "max_kirmizi_sn", "sure_sn"]
    print(df[cols].round(1).to_string(index=False))
    print()
    print(df[cols[1:]].agg(["mean", "std"]).round(2).to_string())

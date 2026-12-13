"""Talep seviyesi kalibrasyonu (şartname bölüm 7): sabit zamanlı programı birkaç talep ölçeğinde koşturur.

Yalnızca EĞİTİM tohumları (1–3) kullanılır. Çıktı: results/kalibrasyon/talep_olcekleri.csv
Çalıştırma: .\\.venv\\Scripts\\python.exe src\\calibrate_demand.py
"""
import config
import pandas as pd
from agents.fixed_time import FixedTimeController
from runner import run_many

SCALES = [0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0]
SEEDS = config.TRAIN_SEEDS[:3]
COLS = ["gecen_arac", "giremeyen_arac", "bitmeyen_arac", "ort_giris_gecikmesi_sn", "ort_bekleme_sn",
        "ort_toplam_bekleme_sn", "ort_duran_arac", "max_duran_arac"]

if __name__ == "__main__":
    jobs = [(FixedTimeController(), {"seed": s, "save": False, "scale": sc, "tag": f"olcek{sc}"})
            for sc in SCALES for s in SEEDS]
    rows = run_many(jobs)
    df = pd.DataFrame(rows)
    out = df.groupby("talep_olcegi")[COLS].mean().round(2)
    out_dir = config.RESULTS_DIR / "kalibrasyon"
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "talep_olcekleri.csv")
    print(f"Sabit zamanlı, eğitim tohumları {SEEDS}, ortalama:")
    print(out.to_string())

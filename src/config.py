"""Ortak ayarlar: yollar, süre, tohumlar, senaryolar.

Kavşak ya da rota değişecekse (örneğin Ankara'ya geçiş) yalnızca bu dosya değişir.
Diğer scriptler ayarları buradan okur.
"""
import os
from pathlib import Path

# SUMO_HOME: sumo_rl import edilmeden ÖNCE ayarlanmalı.
# Bu dosyayı her scriptin en başında import et: `import config`
if os.name == "nt":
    os.environ["SUMO_HOME"] = r"C:\Program Files (x86)\SUMO"
else:  # Colab / Linux (yedek plan)
    import sumo
    os.environ["SUMO_HOME"] = sumo.SUMO_HOME

# --- Yollar ---
ROOT = Path(__file__).resolve().parent.parent
SCENARIO_DIR = ROOT / "scenarios"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"
FIGURES_DIR = ROOT / "paper" / "figures"
TABLES_DIR = ROOT / "paper" / "tables"

# --- Kavşak (Aşama 1: SUMO-RL'nin hazır kavşağı) ---
NET_FILE = SCENARIO_DIR / "2way-single-intersection" / "single-intersection.net.xml"
ROUTE_FILE = SCENARIO_DIR / "2way-single-intersection" / "single-intersection-vhvh.rou.xml"
TS_ID = "t"  # kontrol edilen ışığın id'si (tlLogic id)

# --- Simülasyon ---
NUM_SECONDS = 3600

# --- Tohumlar ---
TRAIN_SEEDS = list(range(1, 11))     # 1–10: eğitim ve hiperparametre ayarı
TEST_SEEDS = list(range(101, 111))   # 101–110: yalnızca test, eğitimde asla kullanılmaz

# --- Şok senaryoları (yalnızca test) ---
# Ayrıntılar CLAUDE.md "Senaryolar" bölümünde. Uygulama kodu henüz yazılmadı.
SHOCK_START = 1200  # sn
SHOCK_END = 1500    # sn
SCENARIOS = {
    "S0_normal": {},
    "S1_yogunluk": {"carpan": 2.0},            # tüm kollarda talep x2
    "S2_tek_kol": {"carpan": 3.0, "kol": None},  # tek kolda talep x3 (kol seçilecek)
    "S3_sensor": {"serit": None},              # gözlemde bir şerit sıfırlanır (şerit seçilecek)
}

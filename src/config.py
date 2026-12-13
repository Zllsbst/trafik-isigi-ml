"""Ortak ayarlar: yollar, süre, tohumlar, senaryolar.

Kavşak ya da rota değişecekse (örneğin Ankara'ya geçiş) yalnızca bu dosya değişir.
Diğer scriptler ayarları buradan okur.
"""
import os
import sys
from pathlib import Path

# Windows konsolu Türkçe karakter ve özel işaretlerde (−, ×, ±) hata vermesin
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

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

# --- Paralel süreç sayısı ---
# Ölçüm (2026-12-02): 10 süreç ~0,28 koşu/sn, 19 süreç ~0,21 koşu/sn (19'da her koşu 2 kat yavaşlıyor).
N_PROCESSES = 10

# --- Genetik algoritma ---
GA_FITNESS_SEEDS = [1, 2, 3]  # uygunluk bu eğitim tohumlarının ortalaması
GA_RNG_SEED = 0               # GA'nın kendi rastgeleliği (tekrar üretilebilirlik için)

# --- Q-Learning / DQN ---
# Üç ödül tanımı (SUMO-RL'nin hazır ödülleri, adlarıyla):
#   diff-waiting-time: bekleme süresindeki azalma (önceki adımın toplam beklemesi − şimdiki) / 100
#   queue            : −(kavşaktaki duran araç sayısı)
#   pressure         : çıkan şeritlerdeki araç − giren şeritlerdeki araç
RL_REWARDS = ["diff-waiting-time", "queue", "pressure"]
RL_EPISODES = 100  # eğitim bölümü sayısı (her bölüm 3600 sn, tohumlar TRAIN_SEEDS içinde döner)

# --- Şok senaryoları (yalnızca test) ---
# Ayrıntılar CLAUDE.md "Senaryolar" bölümünde. Uygulama: src/scenarios.py ve runner.py.
SHOCK_START = 1200  # sn
SHOCK_END = 1500    # sn
SCENARIOS = {
    "S0_normal": {"tur": "yok"},
    # S1: bütün kollarda talep x2 (şok aralığında ek akım eklenir)
    "S1_yogunluk": {"tur": "talep", "carpan": 2.0, "kollar": None},
    # S2: tek kolda talep x3. Doğu kolu seçildi: normalde az trafikli (250 araç/sa) olduğu için
    # ani yığılma yöntemin "talep değişti" diye tepki verip vermediğini gösterir. (Kuzey zaten doygun.)
    "S2_tek_kol": {"tur": "talep", "carpan": 3.0, "kollar": ["e_t"]},
    # S3: şok aralığında yöntemin gördüğü gözlemde bu şeritlerin yoğunluk ve kuyruk değeri 0 olur.
    # Kuzey sağ/düz şeridi seçildi: en kalabalık şerit, arızası en çok zarar verecek olan.
    "S3_sensor": {"tur": "sensor", "seritler": ["n_t_0"]},
}

"""Ortak ayarlar: yollar, süre, tohumlar, senaryolar.

Kavşak ya da rota değişecekse yalnızca bu dosya değişir.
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
# Yeniden üretimi doğrulamak için çıktı başka klasöre yönlendirilebilir (paper/ üzerine yazılmaz):
#   CIKTI_DIZINI=<klasör> -> <klasör>/tables ve <klasör>/figures
if os.environ.get("CIKTI_DIZINI"):
    FIGURES_DIR = Path(os.environ["CIKTI_DIZINI"]) / "figures"
    TABLES_DIR = Path(os.environ["CIKTI_DIZINI"]) / "tables"

# --- Kavşak (SUMO-RL'nin hazır kavşağı) ---
NET_FILE = SCENARIO_DIR / "2way-single-intersection" / "single-intersection.net.xml"
ROUTE_FILE = SCENARIO_DIR / "2way-single-intersection" / "single-intersection-vhvh.rou.xml"
TS_ID = "t"  # kontrol edilen ışığın id'si (tlLogic id)

# --- Simülasyon ---
NUM_SECONDS = 3600
DELTA_TIME = 5     # sn; SUMO-RL karar aralığı (ortamın varsayılanı, ortama ayrıca verilmez)
YELLOW_TIME = 2    # sn; SUMO-RL sarı süresi (ortamın varsayılanı, ortama ayrıca verilmez)

# --- Tohumlar ---
TRAIN_SEEDS = list(range(1, 11))     # 1–10: eğitim ve hiperparametre ayarı
TEST_SEEDS = list(range(101, 111))   # 101–110: yalnızca test, eğitimde asla kullanılmaz
assert set(TEST_SEEDS).isdisjoint(TRAIN_SEEDS), "test ve eğitim tohumları kesişmemeli"
CALIB_SEEDS = TRAIN_SEEDS[:3]        # 1–3: talep ve gözlem kalibrasyonu (calibrate_demand, calibrate_obs)
WEBSTER_SAT_SEEDS = [1, 2]           # Webster doygun akış ölçümü (webster.measure_saturation)

# --- Talep seviyeleri (SUMO --scale ile; rota dosyası değişmez) ---
# Ölçekler notes/talep_seviyeleri.md içindeki kalibrasyonla (sabit zamanlı, eğitim tohumları 1–3) seçildi.
# Talep sayıları gerçek veriye dayanmıyor: VARSAYIM (SUMO-RL'nin hazır vhvh talebi ölçeklenmiş hali).
DEMAND_SCALES = {"az": 0.30, "normal": 0.40, "yogun": 1.00}  # bütün koşularda kullanılan değerler

# --- Paralel süreç sayısı ---
# Ölçüm (2026-12-02): 10 süreç ~0,28 koşu/sn, 19 süreç ~0,21 koşu/sn (19'da her koşu 2 kat yavaşlıyor).
N_PROCESSES = 10

# --- Genetik algoritma ---
GA_FITNESS_SEEDS = [1, 2, 3]  # uygunluk bu eğitim tohumlarının ortalaması
GA_FIT_SEEDS = GA_FITNESS_SEEDS  # şartnamedeki ad
assert set(GA_FIT_SEEDS) <= set(TRAIN_SEEDS)
GA_RNG_SEED = 0               # GA'nın kendi rastgeleliği (tekrar üretilebilirlik için)
GA_FULL = {"pop": 20, "gen": 30}   # tam mod
GA_FAST = {"pop": 16, "gen": 20}   # hızlı mod (zaman darsa)
GA_MUTATION_RATE = 0.2             # şartname bölüm 3

# --- Kural tabanlı ---
# Bütün yöntemlerde ortak yeşil sınırları (öğrenci kararı, Seçenek A, 2026-12-13):
#   en kısa yeşil 5 sn (SUMO-RL min_green, GA/Webster alt sınırı), en uzun yeşil 60 sn.
#   Kural tabanlı, Q-Learning, DQN ve rastgele politikada en uzun yeşil runner.run_episode'da zorlanır.
MIN_GREEN = 5         # sn
MAX_GREEN = 60        # sn
RULE_MIN_GREEN = MIN_GREEN
RULE_MAX_GREEN = MAX_GREEN
RULE_MARGIN = 0.0     # histerezis: yeni faz en az bu kadar fazla kuyruk (0–1 doluluk toplamı) bekletmeli

# --- Webster ---
WEBSTER_MAX_CYCLE = 120  # sn; Y >= 1 (doygun) olursa çevrim bu üst sınırda tutulur
WEBSTER_MAX_GREEN = 60   # sn

# --- Q-Learning / DQN ---
# Üç ödül tanımı, kendi kodumuzda (src/rewards.py). İşaret: trafik kötüleşince ödül azalır.
#   bekleme_farki: önceki adımın toplam beklemesi − şimdiki (giriş şeritleri, sn)
#   kuyruk       : −(giriş şeritlerinde duran araç sayısı)
#   basinc       : −(giriş şeritlerindeki araç − çıkış şeritlerindeki araç)
RL_REWARDS = ["bekleme_farki", "kuyruk", "basinc"]
RL_EPISODES = 100            # eğitim bölümü (her bölüm 3600 sn); eğri yükseliyorsa 150
RL_AGENT_SEEDS = [1, 2, 3, 4, 5]   # ödül başına 5 bağımsız eğitim (ajanın kendi rastgeleliği)
RL_EVAL_EVERY = 10           # her 10 bölümde bir greedy (ε=0, öğrenme kapalı) değerlendirme
RL_EVAL_SEED = 1             # değerlendirme eğitim tohumu (öğrenme eğrisi bundan çizilir)
QL_EPS_DECAY_FRAC = 0.7      # ε 1.0→0.05, bölümlerin ilk %70'inde
# Faz başına kuyruk seviyesi sayısı. 3 seviye (boş / az / çok): 4 faz × 2 × 3^4 = 648 durum.
# 4 seviye 2048 durum verir, şartnamedeki 500–2000 aralığının dışında kalır.
QL_N_LEVELS = 3
DQN_EPS_DECAY_FRAC = 0.5     # ε 1.0→0.05, toplam adımların ilk %50'sinde
# Q-Learning kuyruk kutu eşikleri: eğitim tohumlarında kural tabanlı koşudan faz kuyruk dağılımı;
# boş = 0, diğer eşik kutuları en dengeli dolduran nokta (0,066). src/calibrate_obs.py yazar. Elle tahmin değil.
QL_BINS_FILE = RESULTS_DIR / "kalibrasyon" / "ql_kutu_esikleri.json"
# DQN ödül ölçeği: aynı kalibrasyon koşusundan, her ödül için adım başı |ödül| ortalaması.
DQN_REWARD_SCALE_FILE = RESULTS_DIR / "kalibrasyon" / "dqn_odul_olcegi.json"


# Ek deney (opsiyonel, 2026-12-13): GA ve DQN'i yoğun talepte eğitmek için. Ortam değişkeni
# EGITIM_TALEBI=yogun verilirse ga_train / train_rl / calibrate_obs yoğun talepte (S0_yogun) çalışır;
# çıktı adlarına "_yogun" eklenir, normal talep modellerine dokunulmaz. Varsayılan: normal.
TRAIN_DEMAND = os.environ.get("EGITIM_TALEBI", "normal")
assert TRAIN_DEMAND in DEMAND_SCALES
TRAIN_SCENARIO = f"S0_{TRAIN_DEMAND}"
TRAIN_SUFFIX = "" if TRAIN_DEMAND == "normal" else f"_{TRAIN_DEMAND}"
if TRAIN_SUFFIX:
    DQN_REWARD_SCALE_FILE = RESULTS_DIR / "kalibrasyon" / f"dqn_odul_olcegi{TRAIN_SUFFIX}.json"
YOGUN_DQN_SEEDS = [1, 2, 3]  # yoğun talepte eğitilen DQN modelleri (deneyler_yogun.ps1 "--tohum 1,2,3")

# --- Şok senaryoları (yalnızca test) ---
# Ayrıntılar ALGORITMA_SPEC.md'de. Uygulama: src/scenarios.py ve runner.py.
SHOCK_START = 1200  # sn
SHOCK_END = 1500    # sn
# Her senaryo "normal" talep seviyesinde (DEMAND_SCALES) çalışır; S0_az / S0_yogun yalnızca seviye farkıdır.
# S3 sensör arızası: şok aralığında yöntemin GÖRDÜĞÜ gözlemde seçilen şeritlerin yoğunluk ve kuyruk değeri
# 0 olur (gerçek trafik, ödül ve ölçüm değişmez). k=0 = S0_normal.
S3_LANE_SALT = 7919  # bozuk şerit seçiminin tohumuna eklenen sabit (scenarios.fault_lanes)
SCENARIOS = {
    "S0_normal": {"tur": "yok", "talep": "normal"},
    "S0_az": {"tur": "yok", "talep": "az"},
    "S0_yogun": {"tur": "yok", "talep": "yogun"},
    # S1: bütün kollarda talep x2 (şok aralığında ek akım eklenir)
    "S1_yogunluk": {"tur": "talep", "talep": "normal", "carpan": 2.0, "kollar": None},
    # S2: tek kolda talep x3. Doğu kolu: normalde en az yüklü kollardan biri (Batı ile eşit).
    "S2_tek_kol": {"tur": "talep", "talep": "normal", "carpan": 3.0, "kollar": ["e_t"]},
    # S3 sensör arızası: şok aralığında k şeridin yoğunluk ve kuyruk gözlemi 0'a sabitlenir (durağan sıfır).
    # Hangi şeritlerin bozulduğu TEST tohumundan türetilir (scenarios.fault_lanes): aynı tohum hep aynı
    # şeritleri verir, tohumlar arasında değişir; k şerit, tohumun rastgele sıralamasının ilk k'sıdır
    # (iç içe: k=2'nin şeritleri k=3'te de bozuktur). k=8'de bütün şeritler bozuktur.
    "S3_k1": {"tur": "sensor", "talep": "normal", "k": 1},
    "S3_k2": {"tur": "sensor", "talep": "normal", "k": 2},
    "S3_k3": {"tur": "sensor", "talep": "normal", "k": 3},
    "S3_k4": {"tur": "sensor", "talep": "normal", "k": 4},
    "S3_k6": {"tur": "sensor", "talep": "normal", "k": 6},
    "S3_k8": {"tur": "sensor", "talep": "normal", "k": 8},
    # Kol karartması: tohumdan seçilen bir kolun bütün şeritleri (2 şerit) bozuk.
    "S3_kol": {"tur": "sensor", "talep": "normal", "kol": True},
}
# Bölüm 8 deney matrisi
TEST_SCENARIOS_ALL = ["S0_normal", "S0_az", "S0_yogun", "S1_yogunluk", "S2_tek_kol"]  # bütün yapılandırmalar
S3_K_LEVELS = [1, 2, 3, 4, 6, 8]
TEST_SCENARIOS_SENSOR = [f"S3_k{k}" for k in S3_K_LEVELS] + ["S3_kol"]  # yalnızca sensör kullananlar

# Akıllı Trafik Işığı Kontrolü (YMH453 Makine Öğrenmesi)

Tek bir dört kollu ışıklı kavşakta (SUMO-RL `2way-single-intersection`) altı kontrol yöntemini aynı koşullarda karşılaştırır:
sabit zamanlı, Webster, kural tabanlı, Genetik Algoritma (GA), Q-Learning ve DQN. Q-Learning ve DQN üç ödülle
(bekleme farkı, kuyruk, basınç) eğitilir. Yöntemler normal talepte eğitilir; az/yoğun talepte, ani yoğunluk artışında,
tek kolda yığılmada ve sensör arızasında test edilir. Algoritmalar sıfırdan yazıldı (NumPy / PyTorch).

> **Veri varsayımı:** Trafik talebi gerçek sayım verisi değildir. SUMO-RL'nin sentetik `vhvh` talebi `--scale` ile
> ölçeklendi (az 0,30, normal 0,40, yoğun 1,00; `notes/talep_seviyeleri.md`).

## Klasörler
| Yol | İçerik |
|---|---|
| `src/` | `config.py` (bütün ayarlar), `runner.py` (ortak koşucu), `scenarios.py`, `rewards.py`, `agents/` (yöntemler), eğitim/test scriptleri |
| `src/analysis/` | `make_tables.py`, `make_figures.py`, `stats.py`, ek analizler (`ek_yogun.py`, `ek_davranis.py`) |
| `scenarios/2way-single-intersection/` | ağ ve rota dosyaları |
| `results/` | `summary_all.csv` (bütün test koşuları), `models/`, `kalibrasyon/`, `learning/` (öğrenme eğrileri), `runs/`, `timeseries/` |
| `paper/tables/`, `paper/figures/` | makale tabloları (CSV + LaTeX) ve şekilleri (PDF); şekil notları `paper/figures/README.md` |
| `notes/` | yöntem notları ve analiz kararları (`notes/README.md`) |
| `ALGORITMA_SPEC.md` | deney şartnamesi |

## Kurulum (Windows)
1. SUMO 1.28.0'ı `C:\Program Files (x86)\SUMO` yoluna kur. `SUMO_HOME` koddan ayarlanır; libsumo kullanılmaz.
2. Python 3.12 sanal ortam: `py -3.12 -m venv .venv`, sonra `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.
3. Komutları proje kökünden ve her zaman `.\.venv\Scripts\python.exe` ile çalıştır.

## Deneyleri koşma sırası
Ön hazırlık (sonuçları `results/kalibrasyon/` ve `results/models/` altında hazır):
`src\calibrate_demand.py` (talep ölçekleri), `src\webster.py --talep normal`, `src\calibrate_obs.py` (Q-Learning eşikleri, DQN ödül ölçeği).

| Adım | Komut | Süre (bu bilgisayar, 10 süreç) |
|---|---|---|
| Ana deney: GA → 30 RL modeli → test → tablolar → şekiller → doğrulama | `.\deneyler.ps1` | ~2,5 saat |
| Ek deney: yoğun talepte eğitilen GA ve DQN (önce `$env:EGITIM_TALEBI="yogun"` ile `webster.py --talep yogun` ve `calibrate_obs.py`) | `.\deneyler_yogun.ps1` | ~1,7 saat |
| Ek analiz: davranış izleme koşuları (550 koşu, `summary_all.csv`'ye yazmaz) | `src\tani_izleme.py` | ~12 dk |

Her adım `--resume` ile kaldığı yerden devam eder. Loglar `results/logs/`.

## Tablolar ve şekiller
```
.\.venv\Scripts\python.exe src\analysis\make_tables.py     # paper/tables
.\.venv\Scripts\python.exe src\analysis\make_figures.py    # paper/figures
.\.venv\Scripts\python.exe src\analysis\ek_yogun.py        # tablo_yogun_testleri, tablo_yogun_tohum
.\.venv\Scripts\python.exe src\analysis\ek_davranis.py     # tablo_dqn_basinc_tani, tablo_sensor_k8_davranis, tablo_politika
.\.venv\Scripts\python.exe src\validate.py                 # 10 doğrulama testi -> results/kalibrasyon/dogrulama.txt
```
Çıktıyı `paper/` yerine başka klasöre yazmak için: `$env:CIKTI_DIZINI="C:\gecici"`.
Test tohumları (101–110) hiçbir ayarda kullanılmadı; sonuç görüldükten sonra yapılan analizler `notes/analiz_degisiklikleri.md`'de.

# CLAUDE.md: Akıllı Trafik Işığı Kontrolü (YMH453)

Claude Code için proje bağlamı. Her oturumun başında oku. Kullanıcıya yönelik genel tanıtım: kök `README.md`.

## Proje
Zülal Öz'ün (22290481) YMH453 Makine Öğrenmesi dersi projesi. Sonuçlar Türkçe bir IEEE makalesine dönüşüyor;
her çıktı makalede kullanılabilecek kalitede olmalı.
- Konu: SUMO-RL'nin hazır `2way-single-intersection` kavşağında (temsili dört kollu ışıklı kavşak) sabit zamanlı,
  Webster, kural tabanlı, Genetik Algoritma, Q-Learning ve DQN yöntemlerinin karşılaştırılması; Q-Learning ve DQN için
  üç ödül tanımı (bekleme farkı, kuyruk, basınç); ani yoğunluk artışı, tek kolda yığılma ve sensör arızasında
  bozulma ve toparlanma.
- Tasarımın kaynağı: `ALGORITMA_SPEC.md`. Algoritma notları: `notes/algoritma_<ad>.md`. Analiz kararları:
  `notes/analiz_degisiklikleri.md` (sonuç görüldükten sonra yapılan her şey burada).
- **Sonuçlar ve makale bunlara dayanıyor:** `results/summary_all.csv`, `paper/tables/*`, `paper/figures/*.pdf`,
  `results/models/` (son modeller), `results/kalibrasyon/*`. Bunları değiştirme; değişiklik gerekiyorsa önce sor.

## Çalışma kuralları
- Algoritmalar sıfırdan (NumPy / PyTorch). Hazır RL kütüphanesi (SB3, RLlib) yok; SUMO-RL yalnızca ortam.
- Her yöntem aynı kavşak, aynı rota, aynı süre (3600 sn) ve aynı test tohumlarıyla koşar.
- **Test tohumları 101–110 hiçbir ayarda kullanılmaz.** Ayar yalnızca eğitim tohumlarıyla (1–10).
- Sayı uydurma. Doğrulayamadığını "doğrulanmadı" diye yaz. Talep gerçek veri değil: "varsayım" diye etiketle.
- Sonuç görüldükten sonra yapılan her analiz `notes/analiz_degisiklikleri.md`'ye "sonuç görüldükten sonra" diye yazılır.
- Öğrenen yöntemin kaybettiği durum da bulgudur; dürüstçe raporla.
- Dil: Türkçe, sade anlatım, az akademik terim.

## Ortam (Windows)
- Klasör: `C:\Users\zulal\Desktop\ml-proje\trafik-isigi-ml`. Python 3.12 sanal ortam `.venv`:
  her zaman `.\.venv\Scripts\python.exe ...` (`python`/`pip` PATH'te yanlış Python'a gider).
  Paket kurulumu: `.\.venv\Scripts\python.exe -m pip install ...`.
- SUMO 1.28.0: `C:\Program Files (x86)\SUMO`. `SUMO_HOME` koddan ayarlanır (`src/config.py`, `sumo_rl`'den önce).
- **libsumo kullanma** (DLL hatası); `LIBSUMO_AS_TRACI` ayarlama. TraCI soketi kullanılır.
- "Could not connect to TraCI ... Retrying" / WinError 10061 zararsız yeniden denemedir (`runner.start_env`).
- Windows Uygulama Denetimi (`WinError 4551`) bazı imzasız exe/DLL'leri engelleyebilir.
- PyTorch 2.x CPU. 10 paralel süreç (`config.N_PROCESSES`).
- `*.pt`, `*.pkl`, `*.npz`, `results/**/*.xml`, `results/logs/`, `results/tani/izler/` git'e girmez.
- `kosu.log` / `kosu_yogun.log` UTF-16 (PowerShell Tee-Object); Python'da `decode('utf-16')` ile oku.

## Kavşak ve ortam (sumo-rl 1.4.5, tek ajan)
- Ağ `scenarios/2way-single-intersection/single-intersection.net.xml`, rota `single-intersection-vhvh.rou.xml`
  (SUMO-RL'nin sentetik talebi). Talep seviyeleri SUMO `--scale` ile: az 0,30, normal 0,40, yoğun 1,00
  (`notes/talep_seviyeleri.md`).
- Faz anlamları (net.xml `connection`/`linkIndex`'ten; SUMO-GUI ile gözle teyit edilmedi):
  0 K+G düz/sağ, 1 K+G sol, 2 D+B düz/sağ, 3 D+B sol. Sabit program 33/6/33/6 sn, her yeşilden sonra 2 sn sarı.
- Giriş şeritleri: `n_t_0, n_t_1, e_t_0, e_t_1, s_t_0, s_t_1, w_t_0, w_t_1` (`_0` sağ+düz, `_1` sol).
- Gözlem 21 boyut (4 faz one-hot + 1 en kısa yeşil bayrağı + 8 yoğunluk + 8 kuyruk); eylem `Discrete(4)` =
  hangi yeşil faz. Karar aralığı 5 sn, sarı 2 sn.
- Ortak yeşil sınırları (Seçenek A): en kısa 5 sn, en uzun 60 sn (`config.MIN_GREEN/MAX_GREEN`). RL'de en uzun yeşili
  ortak koşucu zorlar: sınır aşılacaksa eylem (faz + 1) mod 4'e çevrilir (`runner.run_episode`).

## Deney tasarımı
- Eğitim tohumları 1–10 (RL açgözlü değerlendirme tohumu 1, GA uygunluk ve kalibrasyon 1–3), test 101–110. RL: ödül başına 5 bağımsız eğitim
  (tohum 1–5), 100 bölüm. Yoğun talep ek deneyi: DQN tohum 1–3, GA ve Webster yoğun için yeniden.
- Senaryolar: S0 normal / az / yoğun; S1 tüm kollar ×2 (1200–1500 sn); S2 Doğu kolu ×3; S3 sensör arızası
  k = 1,2,3,4,6,8 bozuk şerit (test tohumundan rastgele, `scenarios.fault_lanes`) ve kol karartması.
  Sensörsüz yöntemlerin (sabit, Webster, GA) S3 satırları S0'dan kopyalanır.
- Ana ölçüt `ort_toplam_bekleme_sn` (bekleme + girişte bekleme, bütün araçlar). Emisyon tripinfo `CO2_abs`/`fuel_abs`
  mg; tablolarda kg.
- İstatistik: ortalama ± %95 GA (t), eşleştirilmiş tam Wilcoxon, Holm; model düzeyi karşılaştırmada tam Mann–Whitney.

## Kod düzeni
```
src/config.py          bütün ayarlar (yollar, tohumlar, senaryolar, yöntem ayarları)
src/runner.py          ortak koşucu: run_episode, run_many, collect_summary -> results/summary_all.csv
src/scenarios.py       şok rotaları, sensör arızası     src/rewards.py   üç ödül
src/agents/            fixed_time, rule_based, ga, qlearning, dqn, random_policy, common
src/webster.py, calibrate_demand.py, calibrate_obs.py, ga_train.py, train_rl.py, test_all.py, validate.py
src/tani_izleme.py     ek analiz için davranış izleme koşuları (summary_all'a yazmaz)
src/analysis/          make_tables, make_figures, stats, labels, ek_yogun, ek_davranis
deneyler.ps1           ana koşu (~2,5 sa)          deneyler_yogun.ps1   yoğun talep ek deneyi (~1,7 sa)
```

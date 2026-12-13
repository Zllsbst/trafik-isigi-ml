# Ek deney: yoğun talepte eğitim (2026-12-13, gece koşusu)

Amaç (RQ4): normal talepte (0,40) eğitilen yöntemler yoğun talepte (1,00) kötüleşiyordu. Bu kötüleşme yöntemin
kendisinden mi, yoksa yanlış talepte eğitilmekten mi geliyor? Bunu ayırmak için GA, DQN ve Webster yoğun talepte
yeniden eğitildi/hesaplandı ve yalnızca yoğun talepte test edildi.

- Çalıştırma: `deneyler_yogun.ps1` (ortam değişkeni `EGITIM_TALEBI=yogun`; çıktılar `_yogun` ekli, normal modellere dokunulmadı).
  Log: `results/logs/kosu_yogun.log`. Başlangıç 21:58, bitiş 23:40 (1,7 saat).
- Webster (yoğun): Y = 0,824 < 1, formül uygulanabilir (çevrim üst sınırına gerek kalmadı), C0 = 40,9 sn,
  yeşil süreler [18, 11, 5, 5]. `results/models/webster_yogun.json`.
- DQN ödül ölçeği yoğunda yeniden kalibre edildi (kural tabanlı, eğitim tohumları 1–3): bekleme_farki 33,9,
  kuyruk 13,8, basınç 27,4 (normalde 17,5 / 2,7 / 4,1). `results/kalibrasyon/dqn_odul_olcegi_yogun.json`.
- GA (yoğun): 20 × 30, uygunluk tohumları 1–3, başlangıçta sabit ve yoğun Webster. 49 dk, 352 farklı birey.
  En iyi [31, 14, 12, 5], uygunluk 17,5 sn (sabit 288,9, Webster 84,3). **Uyarı:** en iyi uygunluk son nesillerde
  hâlâ düşüyordu (25. nesil 19,3 → 30. nesil 17,5); GA tam yakınsamamış olabilir.
- DQN (yoğun): 3 ödül × eğitim tohumu 1–3, 100 bölüm, en uzun yeşil 60 sn. 49 dk.
- Test: yoğun talep (S0_yogun), test tohumları 101–110, 110 koşu. Sonuç `paper/tables/tablo_talep` "yoğunda eğitildi" satırları.
- Bağlantı: bir GA bireyinde SUMO bağlantısı koptu (ConnectionResetError), 2. denemede bağlandı (`kosu_hatalari.log`).

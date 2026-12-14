# Grafik notları

Bu dosya `src/analysis/make_figures.py` tarafından üretilir, elle düzenleme.

| Dosya | Not |
|---|---|
| `karsilastirma_ort_toplam_bekleme_sn.pdf` | S0 normal, test tohumları 101–110 (n=10); çubuk = ortalama, hata çubuğu = %95 GA. |
| `karsilastirma_toplam_co2_mg.pdf` | S0 normal, test tohumları 101–110 (n=10); çubuk = ortalama, hata çubuğu = %95 GA. |
| `sok_zaman_serisi.pdf` | Şok senaryoları, test tohumları 101–110 (n=10); 60 sn kayan ortalama; çizgi = tohum ortalaması, gölge = %95 GA; gri bant = şok aralığı 1200–1500 sn; RL için S0'daki en iyi ödül. |
| `ogrenme_egrileri.pdf` | Açgözlü değerlendirme (ε = 0) her 10 bölümde, eğitim tohumu 1; çizgi = 5 bağımsız eğitimin (eğitim tohumu 1–5) medyanı, gölge = en küçük–en büyük; y ekseni logaritmik; Q-Learning ε ilk %70 bölümde, DQN ilk %50 adımda 1.0→0.05. |
| `ga_yakinsama.pdf` | GA, uygunluk tohumları [1, 2, 3]; en iyi birey [7, 5, 5, 5] sn. |
| `adalet_kol_bekleme.pdf` | S0 normal, test tohumları 101–110 (n=10); kol başına ort. toplam bekleme, %95 GA. |
| `sensor_kirilma.pdf` | S3 sensör arızası, test tohumları 101–110; k = şok aralığında (1200–1500 sn) gözlemi 0'a sabitlenen şerit sayısı, şeritler her test tohumunda o tohumdan rastgele seçilir; k=0 = S0 normal. Çizgi = ortalama, gölge = %95 GA (Q-Learning/DQN: 5 eğitim tohumunun ortalaması üzerinden). GA ve Webster sensör kullanmaz: yatay çizgi (S0 değeri). y ekseni logaritmik. |
| `dayaniklilik_profili.pdf` | Dayanıklılık profili, test tohumları 101–110: x = S1 (tüm kollar ×2) bozulması, y = S3 (4 şerit sensörü bozuk, şeritler tohumdan rastgele) bozulması; bozulma = (şoklu − S0) / S0, aynı yöntem ve tohum, ort. toplam bekleme. İşaret = yöntem, renk = ödül tanımı (Q-Learning/DQN; 5 eğitim tohumunun ortalaması), çubuk = %95 GA. Sabit, Webster ve GA sensör kullanmaz: S3 bozulması 0. Sol alt köşe = iki şoka da dayanıklı. |

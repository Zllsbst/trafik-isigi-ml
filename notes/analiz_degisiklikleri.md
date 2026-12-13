# Analiz değişiklikleri (sonuçlar görüldükten sonra yapılanlar)

Bu dosya, test sonuçları görüldükten SONRA analizde (istatistik / tablo tasarımı) yapılan her değişikliği kaydeder.
Modeller, hiperparametreler ve koşular bu değişikliklerden etkilenmedi; yalnızca sonuçların nasıl test edildiği değişti.
Makalede "Yöntem" ya da "Sınırlılıklar" bölümünde açıkça belirtilmeli.

## 1. Sensör kırılma tablosunda Holm ailesi (2026-12-13)
- **Tablo:** `paper/tables/tablo_sensor_kirilma` ("her sensörlü yöntem için GA'yı / Webster'ı geçtiği ilk k").
- **Test:** her k düzeyinde yöntem ile baz (GA ya da Webster) arasında eşleştirilmiş tam Wilcoxon, n = 10 test tohumu
  (Q-Learning/DQN için her test tohumunda 5 eğitim tohumunun ortalaması).
- **İlk sürüm:** Holm düzeltmesi her baz için bütün (yöntem, k) çiftlerine tek aile olarak uygulandı: 7 yöntem × 7 k = 49 test.
- **Sorun:** 10 tohumlu tam Wilcoxon'un alabileceği en küçük iki yönlü p = 2/2^10 ≈ 0,002. Holm'da en küçük p, aile
  büyüklüğüyle çarpılır: 0,002 × 49 ≈ 0,096 > 0,05. Yani 10 tohumun hepsi aynı yönde olsa bile hiçbir fark anlamlı
  **çıkamazdı**. Tablonun bütün hücreleri "fark yok" (=) çıktı; bu bir bulgu değil, testin yapısal olarak gücünün
  olmamasıydı (örneğin Q-Learning basınç k = 0'da GA'dan her tohumda ~5 kat kötü, yine de "=").
- **Değişiklik:** aile, her (yöntem, baz) çifti için 7 k düzeyi (k = 0, 1, 2, 3, 4, 6, 8) oldu. En küçük düzeltilmiş
  p = 0,002 × 7 ≈ 0,014 < 0,05: 10 tohumun hepsi aynı yönde ise anlamlı çıkabilir.
- **Gerekçe:** Sorulan soru yöntem başınadır ("bu yöntem hangi k'da GA'nın gerisine düşer"); her yöntemin kırılma
  noktası ayrı bir sonuçtur ve ayrı raporlanır. Aynı mantık S0 tablosunda da kullanılıyor (her baz için ayrı aile).
- **Bedeli / sınırlılık:** bütün yöntemler birlikte düşünüldüğünde birinci tür hata oranı %5'in üstüne çıkar
  (7 aile). Okuyucu bunu bilmeli; tablo notunda da yazıyor.
- **Zamanlama:** değişiklik, ilk sürümün sonucu (bütün hücreler "=") görüldükten sonra yapıldı. Bu nedenle burada kayıtlı.

## 2. Ödül karşılaştırmasında birim = eğitim tohumu (2026-12-13, öğrenci isteği)
- Önceki tablolarda Q-Learning/DQN satırları, her test tohumunda 5 eğitim tohumunun ortalaması üzerinden test
  ediliyordu (n = 10 test tohumu). Ödüller arası karşılaştırmada asıl bağımsız birim **model** (eğitim tohumu) olduğu
  için yeni tablolar (`tablo_odul_tohum`, `tablo_odul_testleri`) birimi eğitim tohumu yapar: her modelin değeri 10 test
  tohumunun ortalaması, n = 5. Aynı modelin 10 test koşusu bağımsız sayılmaz.
- Test: tam iki yönlü Mann–Whitney (5'e 5), her algoritma × senaryo içinde 3 ödül çifti için Holm. Ödüller arasında
  eğitim tohumu numarası eşleşmesi anlamsız (tohum 1'in basınç modeli ile tohum 1'in kuyruk modeli arasında bir bağ
  yok), bu yüzden eşleştirilmemiş test.
- Güç sınırı: 5'e 5'te en küçük ham p = 2/252 ≈ 0,008, Holm sonrası ≈ 0,024. Ancak iki grup tamamen ayrışırsa anlamlı.
- Bu değişiklik öğrencinin isteğiyle yapıldı, sonuca göre seçilmedi; eski tablolar da (test tohumu düzeyi) duruyor.

## 3. Q-Learning için medyan (2026-12-13, öğrenci isteği)
- Q-Learning'de eğitim tohumları arası dağılım çarpık (örneğin basınç S0: 8,2 … 83,4 sn); ortalama tek bir kötü tohuma
  çok duyarlı. `tablo_ql_medyan` medyan ve [en küçük–en büyük] verir. Ortalamalı tablolar değişmedi.

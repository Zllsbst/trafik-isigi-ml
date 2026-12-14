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

## 4. Ek analizler (2026-12-14, öğrenci isteği; HEPSİ SONUÇLAR GÖRÜLDÜKTEN SONRA YAPILDI)
Yeni eğitim yok, modeller ve mevcut tablolar/şekiller değişmedi; yalnızca yeni dosyalar eklendi. Test tohumları (101–110) hiçbir ayar için kullanılmadı.
- **Yoğun eğitim istatistiği** (`src/analysis/ek_yogun.py` → `tablo_yogun_testleri.csv`, `tablo_yogun_tohum.csv`): yalnızca
  summary_all.csv. S0_yogun; DQN (yoğunda eğitildi) her test tohumunda 3 eğitim tohumunun ortalaması. Eşleştirilmiş tam
  Wilcoxon, 8 çift tek Holm ailesi (çiftler öğrencinin isteğiyle seçildi). Birim test tohumu (n = 10); model düzeyinde
  n = 3 olduğundan model düzeyi test yapılmadı, yalnızca [en küçük–en büyük] verildi.
- **İzleme koşuları** (`src/tani_izleme.py`, çıktı `results/tani/`): S1'de DQN basınç (5 model), S3 k=8'de DQN (15 model)
  ve kural, S0 normal'de bütün yöntemler, 10 test tohumu; 550 koşu. Eğitilmiş modeller yalnızca test modunda koşturuldu
  (save=False, summary_all.csv'ye yazılmadı). Her koşunun ölçütü summary_all'daki ile birebir aynı çıktı (550/550, fark 0),
  yani izleme davranışı değiştirmedi. Bu koşuların amacı sonuç tablosu değil, davranış tanısı.
- **DQN basınç S1 tanısı** (`tablo_dqn_basinc_tani.csv`, `notes/dqn_basinc_tani.md`), **sensör k=8 davranışı**
  (`tablo_sensor_k8_davranis.csv`, `notes/sensor_k8_davranis.md`), **politika özeti** (`tablo_politika.csv`):
  `src/analysis/ek_davranis.py`. Neden ile ilgili cümleler veriye dayalı gözlem ya da "olası açıklama (kanıtlanmadı)".
- Hangi modellerin "çöken" sayılacağı (2 ve 4) önceki tablodan (`tablo_dqn_basinc_s1`) alındı; yani grup, sonuç
  görüldükten sonra tanımlandı.
- Tanım notu: "seçilen eylem" yöntemin istediği fazdır; sumo-rl en kısa yeşil dolmadan gelen değişim isteğini uygulamaz,
  bu yüzden faz payları ve yeşil süreleri saniyelik ışık durumundan ölçüldü. RL'de ölçülen en kısa yeşil 8 sn
  (5 sn karar adımı, 2 sn sarı ve en kısa yeşil kuralının birleşimi).

## 5. Öğrenme eğrisi şeklinde hata (2026-12-14'te fark edildi)
- `make_figures.fig_learning_curves` `results/learning/*_deger.csv` dosyalarının hepsini okuyordu; yoğun talep ek deneyinden
  sonra (23:40) yeniden üretilen `ogrenme_egrileri.pdf`'nin DQN panelinde yoğunda eğitilen 3 modelin eğrileri de
  ayrı "ödül" çizgileri olarak yer alıyor (yoğun talepte değerlendirilmiş, karşılaştırılamaz). Kod düzeltildi
  (`_yogun_` dosyaları dışarıda); şekil dosyası öğrenci onayı olmadan yeniden üretilmedi. Öğrenci onayıyla 2026-12-14'te yalnızca bu şekil yeniden üretildi (her panelde 3 ödül çizgisi, ödül başına 5 eğitim tohumu).
- Şekil notu "3 bağımsız eğitim" diyordu; gerçek sayı ödül başına 5 (eğitim tohumu 1–5, `results/learning/` dosya sayısı).

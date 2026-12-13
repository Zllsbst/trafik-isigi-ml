# CLAUDE.md: Akıllı Trafik Işığı Kontrolü (YMH453)

Bu dosya Claude Code için proje bağlamıdır. Her oturumun başında oku.

## Güncel hedef ve şartname (2026-12-13)
- Tasarımın tek kaynağı repo kökündeki **`ALGORITMA_SPEC.md`** (öğrenci yazdı). Bu dosyadaki eski başlangıç değerleriyle çelişirse şartname geçerli.
- Hedef: 2 gün içinde bütün eğitim ve test koşuları bitsin, sonuçlar `results/summary_all.csv`'de olsun. **Makale yazımı ve Ankara kavşağı şimdilik kapsam dışı.**
- Talep seviyeleri yeniden tanımlandı (`notes/talep_seviyeleri.md`): az 0,30, **normal 0,40**, yoğun 1,00 (vhvh × SUMO `--scale`). Aşağıdaki "Baz sonuç" ve "Kural tabanlı sonuç" bölümleri eski tanımla (vhvh tam = ölçek 1,0) yapıldı; o koşular `results/arsiv/2026-12-02_vhvh_olcek1/` altına taşındı, makalede kullanılmaz.
- Doğrulama testleri: `src/validate.py` (şartname bölüm 10 + test 10: en uzun yeşil ≤ 60 sn), sonuç `results/kalibrasyon/dogrulama.txt`.
- **Seçenek A (2026-12-13):** bütün yöntemlerde en kısa yeşil 5 sn, en uzun yeşil 60 sn (`config.MIN_GREEN/MAX_GREEN`); RL'de koşucu zorlar (`notes/algoritma_qlearning.md`). İlk koşu (eşit olmayan sınırlar) `results/arsiv/ilk_kosu_esitsiz_sinirlar/`. Yeni matris: 5 eğitim tohumu (1–5), S0 az/normal/yoğun, S1, S2, S3 k=1,2,3,4,6,8 + kol karartması; S3 bozuk şeritleri test tohumundan rastgele (`scenarios.fault_lanes`).
- Emisyon birimi teyit edildi: tripinfo `CO2_abs` ve `fuel_abs` mg (sumo.dlr.de/docs/Simulation/Output/TripInfo.html; yakıt SUMO 1.14.0'dan beri mg, sumo.dlr.de/docs/Models/Emissions.html).

## Proje nedir?
Zülal Öz'ün (22290481) YMH453 Makine Öğrenmesi dersi projesi. Konu hocaya sunuldu ve onaylandı. Sonuçlar bir **IEEE formatında makaleye** dönüşecek; bu yüzden her çıktı makalede kullanılabilecek kalitede olmalı.

**Başlık:** Ankara'daki Bir Kavşak İçin Akıllı Trafik Işığı Kontrolü: Sabit Zamanlı, Kural Tabanlı, Q-Learning, DQN ve Genetik Algoritma Yöntemlerinin Karşılaştırılması

**Teslimatlar:** kod + sonuçlar, IEEE makale, sunum (canlı SUMO-GUI demosu), final sınavında projeyle ilgili soru. Makale ve sunum tarihleri henüz duyurulmadı. **Makale dili Türkçe** (öğrenci kararı, 2026-12-13; `labels.py` LANG="tr"). Etiketler tek yerde, dil gerekirse değişebilir.

**Araştırma sorusu:** Hangi yöntem ve hangi ödül tanımı, gerçek bir Ankara kavşağında bekleme süresini, emisyonu ve adaleti birlikte iyileştiriyor? Bu yöntemler ani trafik değişimlerinde ne kadar bozuluyor ve ne kadar hızlı toparlanıyor?

**Makaleye yazılacak katkı cümlesi (hocanın "yenilik nerede" sorusunun cevabı):**
1. Gerçek bir Ankara kavşağı (OSM geometrisi) üzerinde beş yöntemin aynı koşullarda adil karşılaştırması.
2. Q-Learning ve DQN için üç farklı ödül tanımının sistematik karşılaştırması.
3. Sadece bekleme süresine değil emisyon ve adalete de bakılması.
4. Normal trafikte eğitilen yöntemlerin ani trafik değişimlerinde (yoğunluk artışı, tek koldan yığılma, sensör arızası) bozulma ve toparlanma açısından ölçülmesi.

## Yöntemler
1. Sabit zamanlı kontrol (baz yöntem) — **tamamlandı**
2. Kural tabanlı kontrol (en uzun kuyruğa yeşil, min 5 / max 60 sn yeşil; 2026-12-13'e kadar min 10) — **tamamlandı**, onaylandı 2026-12-02; not: `notes/algoritma_kural_tabanli.md`
3. Q-Learning (tablo tabanlı) — kod yazıldı, duman testi geçti, **onay bekliyor**; not: `notes/algoritma_qlearning.md`
4. DQN — kod yazıldı, duman testi geçti, **onay bekliyor**; not: `notes/algoritma_dqn.md`
5. Genetik Algoritma (yeşil süreleri optimize eder) — kod yazıldı, duman testi geçti, **onay bekliyor**; not: `notes/algoritma_ga.md`

## Çalışma kuralları
- **Algoritmaları Claude Code yazar, öğrenci inceler.** Q-Learning, DQN ve GA'yı **sıfırdan yaz** (NumPy / PyTorch). Hazır RL kütüphanesi (Stable-Baselines3, RLlib vb.) ana yöntem olarak kullanılmaz; hoca "hazır kütüphaneyi çalıştırmışsın" eleştirisinden kaçınmak istiyor. SUMO-RL sadece simülasyon ortamı (durum, ödül, adım) olarak kullanılır. Kod okunaklı olsun, yorumlar sade Türkçe olsun.
- **EĞİTİM ÖNCESİ ONAY KAPISI (zorunlu).** Her algoritmayı yazdıktan sonra:
  1. `notes/algoritma_<ad>.md` dosyası hazırla. Sade Türkçe, az kavramla: algoritma nasıl çalışıyor, neden seçildi, durum/eylem/ödül tanımı, hiperparametreler ve değerleri, kodda hangi dosyada ve fonksiyonda. Öğrenci bunu final sınavında anlatabilmeli.
  2. Öğrenciye özetle ve **onay bekle**. Onay gelmeden uzun eğitim ya da GA koşusu başlatma.
  3. Onaydan önce sadece **duman testi** serbest: 1–2 kısa bölüm (episode) ya da birkaç GA bireyi, kodun hatasız çalıştığını görmek için.
  4. Uzun koşudan önce tek bir simülasyonun kaç saniye sürdüğünü ölç, toplam süreyi tahmin et, öğrenciye söyle.
- Her yöntemi aynı ayarlarla çalıştır: aynı kavşak, aynı rota dosyası, aynı süre, aynı test tohumları. Karşılaştırma adil olmalı.
- Sayı uydurma. Bir sonuç beklenmedik ya da belirsizse tahmin etme, çıktıdan doğrula. Talep sayıları gerçek veriye dayanmıyorsa "varsayım" diye açıkça etiketle (hem kodda hem makale notlarında).
- Sonucun "öğrenen yöntem hep kazanır" çıkması gerekmez. Kaybettiği durum da bulgudur; dürüstçe raporla.
- Dil: Türkçe, sade anlatım. Öğrenci çok akademik terim kullanmadan açıklama istiyor.

## Ortam (Windows, kısıtlı bilgisayar)
- Proje klasörü: `C:\Users\zulal\Desktop\ml-proje\trafik-isigi-ml` (boşluksuz ve Türkçe karaktersiz yol şart; eskisi sorun çıkardı).
- **Python 3.12 sanal ortam:** `.venv`. Komutları her zaman şöyle çalıştır: `.\.venv\Scripts\python.exe ...`
  - `python` ya da `pip` yazma. PATH'te MinGW'nin (`C:\msys64\ucrt64`) Python 3.14'ü var, yanlış Python'a gider.
  - Paket kurulumu: `.\.venv\Scripts\python.exe -m pip install ...`. `pip.exe` doğrudan çalıştırılırsa Windows Uygulama Denetimi engelleyebilir.
- **SUMO:** Resmi kurulum `C:\Program Files (x86)\SUMO` çalışıyor (sürüm 1.28.0). pip ile gelen `eclipse-sumo` içindeki `sumo.exe` çalışmadı. Windows'ta `SUMO_HOME` bu yola ayarlanır.
- `libsumo` bu makinede yüklenemedi (DLL hatası, nedeni doğrulanmadı). **Kullanma**, `LIBSUMO_AS_TRACI` ayarlama. Bu yüzden SUMO ile Python TraCI soketi üzerinden konuşur, libsumo'dan yavaştır.
- Windows Uygulama Denetimi (`WinError 4551`) bazı imzasız `.exe` ve DLL dosyalarını engelliyor. Yeni bir araç kurarken bu hatayı beklenen bir durum say.
- Her scriptin en üstünde, `sumo_rl` import edilmeden ÖNCE:
  ```python
  import os
  if os.name == "nt":
      os.environ["SUMO_HOME"] = r"C:\Program Files (x86)\SUMO"
  else:  # Colab / Linux (yedek plan)
      import sumo
      os.environ["SUMO_HOME"] = sumo.SUMO_HOME
  from sumo_rl import SumoEnvironment
  ```
- Pylance'ın `env.step` için "tuple size mismatch" ve `.get()` için `str | None` uyarıları yanlış alarmdır, kod çalışıyor. Yok say ya da `# type: ignore`.

## Eğitim bu bilgisayarda yapılacak (Colab yedek plan)
Karar: Eğitim ve deneyler yerel bilgisayarda. Avantajı: oturum kopmaz, SUMO-GUI demosu aynı makinede hazırlanır, dosyalar yerelde kalır. Tek kavşak için GPU gerekmez. Dikkat edilecekler:
- **PyTorch'u erken test et:** `.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__)"`. libsumo'nun DLL'i yüklenemedi; PyTorch'un DLL'leri de benzer sorun çıkarabilir. Çıkarsa DQN için (a) NumPy ile kendi küçük sinir ağını yaz ya da (b) yalnızca DQN eğitimini Colab'da yap.
- **Hız:** libsumo olmadığı için simülasyon yavaş olabilir. İlk iş tek simülasyonun süresini ölç, tüm planı ona göre kur.
- **Paralel çalıştır:** Tohum/koşu başına ayrı süreç (`multiprocessing`), çekirdek sayısı eksi 1 kadar. Her süreç kendi `SumoEnvironment` nesnesini açar; port çakışması çıkarsa doğrula. Çıktı dosyaları süreç başına ayrı olsun.
- **Checkpoint:** DQN modeli, Q tablosu ve GA nesli her N adımda diske kaydedilsin. Koşu yarıda kesilirse kaldığı yerden devam edebilsin (`--resume`).
- **Bilgisayar uykuya geçmesin** (Ayarlar > Güç), uzun koşuda şarjda olsun. Loglar dosyaya yazılsın, terminal kapanınca kaybolmasın.
- Eğitilmiş modeller (`*.pkl`, `*.pt`) git'e girmez; `results/models/` altında durur ve Drive'a yedeklenir.
- Colab yedek plan olarak kalır (SUMO-GUI orada çalışmaz, canlı demo yerelde yapılır).

## Proje yapısı
```
src/
  config.py            ortak ayarlar: yollar, süre, tohumlar, senaryolar, GA/RL ayarları, N_PROCESSES=10
  runner.py            ortak koşucu: run_episode (ölçütler, zaman serisi, run_meta, şok/sensör, learn kancası),
                       run_many (paralel), collect_summary -> results/summary_all.csv
  scenarios.py         S1/S2 talep şoku için rota üretimi (scenarios/generated/), S3 sensör arızası (gözlem bozma)
  fixed_time.py        sabit zamanlı, 10 test tohumu (S0)       rule_based.py  kural tabanlı, 10 test tohumu (S0)
  ga_train.py          GA eğitimi (--resume, --smoke)            ga_test.py     GA en iyi programını test eder
  train_rl.py          Q-Learning/DQN eğitimi (--algo, --reward, --resume, --smoke; 6 model paralel)
  test_all.py          bütün yöntemler x senaryolar x test tohumları -> summary_all.csv
  inspect_env.py, time_one_sim.py, fixed_time_test.py   yardımcı / eski denemeler
  agents/              fixed_time.py, rule_based.py, ga.py, qlearning.py, dqn.py, common.py (gözlem yapısı, ε)
  analysis/            make_tables.py, make_figures.py, labels.py (TR/EN etiketler, LANG), stats.py (GA, Wilcoxon)
deneyler.ps1           akşam koşusu: GA -> RL eğitimi -> test -> tablolar -> grafikler (log: results/logs/deneyler.log)
scenarios/2way-single-intersection/   SUMO-RL'nin hazır kavşağı (sumo_rl paketinden kopyalandı)
scenarios/ankara/                     Ankara kavşağı (OSM'den üretilecek)         [yazılacak]
results/        CSV'ler, tripinfo XML'leri (XML'ler git'e girmez), models/
paper/figures/  makale grafikleri (PDF)
paper/tables/   makale tabloları (CSV + LaTeX)
notes/          kaynak notları ve algoritma_<ad>.md dosyaları
requirements.txt
```
`.venv/`, `__pycache__/`, `*.pkl`, `*.pt` ve `results/**/*.xml` git'e girmez.

## İki aşamalı kavşak planı
**Aşama 1 (şimdi):** Hazır `2way-single-intersection` üzerinde bütün yöntemleri yaz ve test et. Böylece Ankara verisi beklerken kod hazır olur.
**Aşama 2:** Ankara kavşağı hazır olunca aynı kodla yeniden koş. **Bu yüzden kod kavşaktan bağımsız yazılmalı:** faz sayısı, şerit sayısı, gözlem boyutu ve eylem sayısı ortamdan okunsun, koda sabit sayı yazılmasın (örneğin GA kromozom uzunluğu = yeşil faz sayısı). Kavşak ve rota dosyası yalnızca `config.py` içinde değişsin.

## Ankara kavşağı nasıl hazırlanacak
Öğrenci kavşağı kendisi seçer (gerçek bir yer, uydurulmaz). Önerilen kriterler: ışıklı, mümkünse dört kollu, çevresinde çok sayıda başka ışıklı kavşak olmayan, OSM'de `highway=traffic_signals` ile işaretli.
1. **OSM verisini al:** openstreetmap.org > Dışa Aktar ile kavşak çevresinde yaklaşık 500 m x 500 m'lik bir kutuyu `.osm` olarak indir. (OSM Web Wizard bir tarayıcı penceresi açıp Python araçlarını çalıştırıyor; bu bilgisayarda Uygulama Denetimi sorun çıkarabilir, bu yüzden `.osm` indirmek daha güvenli.) Tarihi ve kutu koordinatlarını `notes/` altına yaz, makalede gerekecek.
2. **Ağa çevir:** SUMO'nun `netconvert` aracı ile. Örnek (seçenek adlarını `netconvert --help` ile doğrula, sürüme göre değişebilir):
   `netconvert --osm-files ankara.osm -o ankara.net.xml --geometry.remove --roundabouts.guess --junctions.join --tls.guess-signals --tls.discard-simple --tls.join`
3. **Kontrol et:** `ankara.net.xml` içinde `tlLogic` kaydını bul, faz sayısını ve sürelerini oku. SUMO-GUI ile (çalışıyorsa) ağı gözle kontrol et: şeritler, dönüş izinleri, ışık yerleri doğru mu? Gerekirse `netedit` ile düzelt.
4. **Sadece merkez kavşağı kontrol et:** `SumoEnvironment(..., ts_ids=[merkez_ışık_id])`. Diğer ışıklar kendi programında kalır ya da ağı tek ışık kalacak şekilde kırp.
5. **Işık süresi:** Gerçek kavşakta çevrim süresini ve yeşil süreleri öğrenci kronometreyle ölçebilir. Ölçülürse sabit zamanlı baz yöntem bu gerçek programa yakın kurulur. Ölçülmezse netconvert'in ürettiği program kullanılır ve makalede açıkça belirtilir.
6. **Trafik talebi (en kritik nokta):**
   - Gerçek sayım verisi varsa (belediye, üniversite çalışmaları, öğrencinin kendi sayımı) onu kullan. Öğrenci kavşakta 15 dakika video çekip kol başına araç sayabilir; bu küçük ama gerçek bir veri olur.
   - Yoksa `randomTrips.py` ya da elle `flow` tanımı ile **varsayılan** talep oluştur: sabah ve akşam tepe için saatlik araç sayıları. Bu sayılar makalede "varsayım" olarak tablolanır. Gerçek geometri + varsayılan talep dürüstçe böyle anlatılır.
   - Kalibrasyon kuralı: sabit zamanlı kontrolle kavşak ne boş ne tamamen kilitlenmiş olsun (az, normal ve yoğun için ayrı dosyalar).
7. **Doğrulama:** Sabit zamanlı kontrolle çalıştır; `teleport` uyarısı, ağa giremeyen araç (`BUF`) sayısı ve ortalama bekleme makul mü bak. Sonuçları `notes/ankara_kavsagi.md` içine yaz.
8. **Makale için kaydet:** kavşak adı ve koordinatı, OSM indirme tarihi, netconvert komutu, talep tablosu, ışık programı.

## Senaryolar
Her senaryo `config.py` içinde tanımlı, rota dosyaları ayrı.
- **S0 Normal:** eğitim senaryosu. Ayrıca az / normal / yoğun talep seviyeleri.
- **Şok senaryoları (yalnızca test, eğitimde görülmez):**
  - **S1 Ani yoğunluk artışı:** tüm kollarda talep ×2, 1200–1500. saniyeler arası (5 dk). Süreler `config.py`'de değiştirilebilir.
  - **S2 Tek kolda yığılma:** bir kolda talep ×3, aynı aralıkta. Tüm kolları aynı oranda artırmak uyum yeteneğini zorlamaz; asimetrik şok asıl farkı gösterir.
  - **S3 Sensör arızası:** gözlemde bir şeridin değeri sıfırlanır (TraCI'den okunan değer değil, yöntemin gördüğü gözlem bozulur). Sabit zamanlı ve GA sensör kullanmadığı için etkilenmez; Q-Learning, DQN ve kural tabanlı etkilenir.
  - **S4 Şerit kapanması / kaza (zaman kalırsa):** TraCI ile bir şeridi kapat ya da bir aracı durdur.
- **Ek deney (zaman kalırsa, güçlü bir bulgu verir):** Q-Learning ve DQN'i normal trafik yerine **normal + şok karışımıyla** yeniden eğit ve "şoku daha önce gören" ile "görmeyen" sürümlerin farkını göster. GA için karşılığı: uygunluğu birden fazla senaryonun ortalamasıyla hesaplamak.

## Ölçütler
Hepsi her yöntem ve her senaryo için raporlanır.
- Temel: `ort_bekleme_sn` (araç başına), `max_bekleme_sn`, `ort_zaman_kaybi_sn`, `gecen_arac`, `ort_duran_arac`, `max_duran_arac`.
- Çevre: `toplam_co2_mg`, `toplam_yakit_mg`. Birimin mg olduğunu SUMO belgesinden bir kez teyit et.
- Adalet: en uzun bekleyen araç, kol başına ortalama bekleme (kollar arası fark), bir kolun en uzun süre yeşil almama süresi.
- Dayanıklılık: **zirve kuyruk** (şok sırasındaki en yüksek duran araç sayısı), **bozulma yüzdesi** ((şoklu − normal) / normal), **toparlanma süresi** (şok bittikten sonra duran araç sayısının normal seviyenin %10 yakınına dönmesi için geçen saniye), şok aralığındaki toplam bekleme (eğri altı alan).
- `info` değerleri o anın fotoğrafıdır; rapor için bütün simülasyonun ortalaması ya da `tripinfo` XML'i kullanılır (`--tripinfo-output`, `--device.emissions.probability 1`). Zaman serisi için her adımda duran araç sayısı kaydedilir.
- `departDelay` (girişte bekleme) artık ölçülüyor: koşucu `--tripinfo-output.write-unfinished` ve `--tripinfo-output.write-undeparted` kullanıyor, böylece bitmeyen ve hiç giremeyen araçlar da sayılıyor. Ana bekleme ölçütü `ort_toplam_bekleme_sn` = waitingTime + departDelay, bütün araçlar üzerinden. Eski tanım `ort_bekleme_sn` (yalnızca bitirenler) karşılaştırma için duruyor.

## Deney tasarımı ve istatistik
- Eğitim tohumları 1–10, **test tohumları 101–110** (eğitimde asla kullanılmaz). Her yöntem × senaryo × (varsa ödül) için 10 test tohumu.
- Hiperparametre ayarı yalnızca eğitim tohumlarıyla yapılır. Test sonuçlarına bakıp ayar değiştirme.
- Rapor: ortalama ± %95 güven aralığı. Yöntemleri aynı tohumlar üzerinden **eşleştirilmiş** karşılaştır (örneğin Wilcoxon) ve baz yönteme göre yüzde iyileşmeyi yaz. Farkın tohum gürültüsünden büyük olup olmadığını belirt.
- Her koşu kaydı: tarih, git commit kodu, tohum, hiperparametreler, süre (`run_meta.json`).

## Çıktı kuralları (makaleye girecek her şey)
- Sonuçlar tek bir uzun biçimli CSV'de toplanır: `results/summary_all.csv` (senaryo, yöntem, ödül, tohum, ölçütler). Analiz kodu hep bu dosyadan okur.
- `src/analysis/make_figures.py` ve `make_tables.py` her şeyi baştan üretir; grafikler elle çizilmez. Çıktılar `paper/figures/` (vektör PDF) ve `paper/tables/` (CSV ve LaTeX) altına yazılır.
- Gerekli grafikler: Q-Learning ve DQN öğrenme eğrileri (ödül tanımı başına), GA yakınsama grafiği, yöntem karşılaştırma çubukları (güven aralıklı), şok senaryosunda zaman serisi (duran araç sayısı, ortalama ± gölge, şok aralığı işaretli), bozulma ve toparlanma tablosu, kol başına bekleme (adalet), eğitim süresi karşılaştırması.
- Biçim: IEEE tek sütun genişliği yaklaşık 3,5 inç, iki sütun 7,16 inç. Renk körü dostu palet, eksenlerde birim, tutarlı yöntem renkleri, okunaklı yazı boyutu.
- Her tablo ve grafiğin altına hangi tohumlar ve senaryo ile üretildiğini yazan kısa not (`paper/figures/README.md`).

## Senaryo ve ayarlar (aşama 1, hazır kavşak)
- Ağ: `scenarios/2way-single-intersection/single-intersection.net.xml`
- Rota: `single-intersection-vhvh.rou.xml` (diğerleri: `gen`, `horizontal`, `vertical`).
- **Rota dosyalarındaki talep** (araç/saat, ilk 3600 sn'de geçerli olan blok; hepsi SUMO-RL'nin hazır sentetik talebi, gerçek veri değil):

  | Dosya | Kuzey | Güney | Doğu | Batı | Toplam | Not |
  |---|---|---|---|---|---|---|
  | vhvh | 1000 | 1000 | 250 | 250 | 2500 | 25000 sn'de bir yön değiştirir; 3600 sn'lik koşuda yalnızca ilk blok (dikey ağır) görülür |
  | vertical | 850 | 850 | 400 | 400 | 2500 | sabit |
  | horizontal | 400 | 400 | 850 | 850 | 2500 | sabit |
  | gen | 400 | 400 | 1200 | 1200 | 3200 | 100000 sn'de artar |

  Kol başına dağılım (vhvh, Kuzey): düz 350, sağ 350, sol 300. Sola dönüşler ayrı şeritte (`_1`).
- **departDelay kontrolü (sabit zamanlı, vhvh, tohum 101–105):** Kuzey ve Güney kolları **aşırı doygun**. Her kola saatte 1000 araç geliyor, yaklaşık 795'i yolculuğunu bitiriyor. Bitirenlerin ortalama `departDelay` değeri Kuzey/Güney'de ~85–93 sn (en çok ~1750 sn), Doğu/Batı'da 0,4 sn. Tohum başına ~150 araç 60 sn'den fazla ağa girmeyi bekledi. Ağa hiç giremeyen ya da 3600 sn'de hâlâ ağda olan ~400 araç `tripinfo`'da **hiç yok**.
  - Sonuç: baz tablodaki `ort_bekleme_sn` (66.9) yalnızca ağa giren ve bitiren araçları sayıyor. Bekleme + departDelay ortalaması ~130–136 sn. Ortak koşucuda (madde 5) `departDelay` ayrı ölçüt olarak eklenecek ve bitmeyen araçlar `--tripinfo-output.write-unfinished` ile sayılacak (seçenek adını `sumo --help` ile doğrula).
  - Adalet: Kuzey/Güney araçları ~82 sn, Doğu/Batı araçları ~19 sn bekliyor (sabit program 33/33 sn eşit yeşil veriyor, talep ise 4 kat farklı).
- Süre: `num_seconds=3600`
- Kavşak ışık programı (`tlLogic id="t"`): 4 yeşil faz, süreler **33, 6, 33, 6 sn**, her yeşilden sonra 2 sn sarı, çevrim 86 sn. `state` metinleri 12 karakter (12 hareket).
- **Faz anlamları** (net.xml `connection` satırlarından, `linkIndex` ile çıkarıldı; SUMO-GUI ile gözle teyit edilmedi):
  - Faz 0 `GGrrrrGGrrrr` (33 sn): Kuzey + Güney düz ve sağa
  - Faz 1 `rrGrrrrrGrrr` (6 sn): Kuzey + Güney sola
  - Faz 2 `rrrGGrrrrGGr` (33 sn): Doğu + Batı düz ve sağa
  - Faz 3 `rrrrrGrrrrrG` (6 sn): Doğu + Batı sola
- **Şeritler (8 giriş):** `n_t_0, n_t_1, e_t_0, e_t_1, s_t_0, s_t_1, w_t_0, w_t_1`. Her kolda `_0` = sağ + düz, `_1` = yalnızca sola dönüş.
- **Ortam (`inspect_env.py` çıktısı, sumo-rl 1.4.5):** gözlem 21 boyut, değerler 0–1 = 4 (faz one-hot) + 1 (min yeşil doldu mu) + 8 (şerit yoğunluğu) + 8 (şerit kuyruğu). Eylem `Discrete(4)`: **"hangi yeşil faz yansın"** (koru/geç değil). Varsayılanlar: `delta_time=5`, `min_green=5`, `yellow_time=2`, `max_green=50`.
- **SUMO-RL hazır ödülleri:** `diff-waiting-time` (varsayılan; bekleme süresindeki azalma /100), `queue` (−toplam kuyruk), `pressure`, `average-speed`. Özel fonksiyon da verilebilir (`reward_fn=fonksiyon`).
- `env.reset()` sırasında görülen "Retrying in 1 seconds" TraCI bağlantı denemesidir, zararsız.
- SUMO-RL tek ajanlı modda `env.step(action)` 5 değer döndürür: `obs, reward, terminated, truncated, info`. `fixed_ts=True` iken eylemler yok sayılır ve kavşağın kendi programı çalışır.
- `info` anahtarları: `step`, `system_total_stopped`, `system_total_waiting_time`, `system_mean_waiting_time`, `system_mean_speed`, `t_stopped`, `t_accumulated_waiting_time`, `t_average_speed`, `agents_total_stopped`, `agents_total_accumulated_waiting_time`.

## Yöntem tasarım başlangıç değerleri (onay kapısında öğrenciyle gözden geçirilecek)
- **GA:** kromozom = yeşil faz süreleri (alt/üst sınır örn. 5–60 sn); uygunluk = ortalama bekleme süresi, 2–3 sabit eğitim tohumunun ortalaması; popülasyon 20, nesil 30, turnuva seçimi, gen bazlı çaprazlama, mutasyon %10 ±5 sn, elitizm 1–2.
- **Q-Learning:** durum = her yöndeki yoğunluğun 4 gruba ayrılması (boş, az, orta, çok) + mevcut faz, 500–2000 durum; eylem = fazı koru ya da sonraki faza geç; α=0.1, γ=0.95, ε 1.0→0.05. Üç ödül tanımı: bekleme süresindeki azalma, kuyruk uzunluğu, toplam bekleyen araç.
- **DQN:** aynı durum/eylem/ödül yapısı, tablo yerine sinir ağı, replay buffer ve hedef ağ; aynı üç ödül tanımı.
- **Kural tabanlı:** en çok araç bekleyen yöne yeşil, minimum yeşil süresi ile sık değişimi önle.

## Baz sonuç (sabit zamanlı, rota: vhvh, 10 test tohumu 101–110, ortak koşucu, ortalama ± std)
- gecen_arac: 2091.2 ± 2.3, bitmeyen_arac: 60.5 ± 1.1, **giremeyen_arac: 348.3 ± 2.1**
- ort_bekleme_sn (yalnızca bitirenler, eski tanım): 67.07 ± 0.94
- **ort_toplam_bekleme_sn (bekleme + girişte bekleme, bütün araçlar; ana ölçüt): 291.04 ± 2.91**
- ort_giris_gecikmesi_sn: 230.98 ± 2.66
- ort_duran_arac: 41.75 ± 0.54
- kol_bekleme_farki_sn: 342.93 ± 4.95 (kol başına ort_toplam_bekleme: Kuzey 358.9, Güney 359.0, Doğu 19.3, Batı 19.4 sn), max_kirmizi_sn: 45 (her kol)
- Tek koşu ~33 sn (10 paralel süreçle), 10 tohumun tamamı 36 sn.
- Dosyalar: `results/summary_all.csv`, `results/runs/`, `results/timeseries/`. Eski 5 tohumlu `results/fixed_time_summary.csv` ve `results/tripinfo_fixed_*.xml` artık kullanılmıyor (101–105 sonuçları yenisiyle birebir aynı).

## Kural tabanlı sonuç (vhvh, 10 test tohumu, ortalama ± %95 GA; ayrıntı `notes/algoritma_kural_tabanli.md`)
- ort_toplam_bekleme_sn: 20.42 ± 0.40 (sabit: 291.0, −93%), gecen_arac 2468 (+18%), giremeyen 0, ort_duran_arac 13.6 (−67%), CO2 −33%, kol_bekleme_farki 27.5 sn (−92%).
- Kötüleşen: max_kirmizi_sn 77 (sabit: 45). Eşleştirilmiş Wilcoxon p = 0.002 (bütün ölçütlerde 10/10 tohum aynı yönde).
- Fark büyük ölçüde sabit programın vhvh talebine uymamasından geliyor; GA ile optimize edilmiş sabit program daha adil bir ikinci baz olacak.

## Açık işler ve sıradaki adımlar
1. ~~`src/inspect_env.py` çıktısını al~~ **tamamlandı** (2026-12-02), sonuç "Senaryo ve ayarlar" bölümünde. Açık karar: Q-Learning/DQN eylemi "fazı koru / sonrakine geç" mi olsun, SUMO-RL'nin "4 fazdan birini seç" eylemi mi?
2. ~~Rota dosyasının trafik talebini oku; `departDelay` kontrolü yap~~ **tamamlandı** (2026-12-02), sonuç "Senaryo ve ayarlar" bölümünde. Açık karar: ana rota vhvh mi kalsın (Kuzey/Güney aşırı doygun) yoksa daha dengeli bir talep mi seçilsin; az/normal/yoğun seviyeleri hangi dosyadan türetilsin.
3. `src/config.py`: kavşak, rota, süre, tohumlar, senaryolar, SUMO_HOME tek yerde.
4. ~~Tek simülasyonun süresini ölç, `torch` kurulumunu test et~~ **tamamlandı** (2026-12-02):
   - `src/time_one_sim.py` ile tek 3600 sn'lik koşu (vhvh, tohum 1, tek ölçüm): sabit mod **15,9 sn**, RL modu (720 karar adımı, rastgele eylem) **10,9 sn**. Makine: 20 mantıksal çekirdek, ~40 GB RAM → paralelde 19 süreç.
   - PyTorch **2.15.0+cpu** kuruldu (`--index-url https://download.pytorch.org/whl/cpu`), DLL sorunu yok. 21→64→4'lük küçük ağda 1000 eğitim adımı 0,29 sn. `requirements.txt` güncellendi.
   - Kaba süre tahmini (seri / 19 paralel; gerçek süre ölçülecek): Q-Learning 3 ödül × 100 bölüm ≈ 55 dk / ~5 dk; GA 20 birey × 30 nesil × 3 tohum = 1800 koşu ≈ 8 sa / ~25 dk; test 9 yapılandırma × 4 senaryo × 10 tohum = 360 koşu ≈ 80 dk / ~5 dk.
5. ~~Ölçüm altyapısı~~ **tamamlandı** (2026-12-02): `src/runner.py`. Yöntem arayüzü: `name`, `fixed_ts`, `reset(env)`, `act(obs, env)`, `params()`. `run_episode()` tek koşu, `run_many()` paralel, `collect_summary()` → `summary_all.csv`. Kollar ve kırmızı süre ışığın `getControlledLinks` bilgisinden, giremeyen araçların kolu rota dosyasından bulunur (kavşaktan bağımsız). Kırmızı süre 1 sn çözünürlükte, zaman serisi 5 sn. Şok ölçütleri (zirve kuyruk, toparlanma) 7. adımda zaman serisinden hesaplanacak.
6. Kural tabanlı **tamamlandı**. GA, Q-Learning, DQN **kod + duman testi tamamlandı (2026-12-02), onay bekliyor**. Uzun koşular öğrenci tarafından akşam `deneyler.ps1` ile yapılacak (~3–3,5 sa).
   Onayda konuşulacak: eylem = "4 fazdan birini seç" (koru/geç değil); üçüncü ödül = pressure (kuyruk ile toplam bekleyen araç SUMO-RL'de aynı şey); 100 bölüm; GA uygunluğu = ort_toplam_bekleme_sn, tohum 1–3.
7. Şok senaryoları **kod tamamlandı** (`src/scenarios.py`, `config.SCENARIOS`): S1 tüm kollar x2, S2 Doğu kolu (`e_t`) x3, S3 Kuzey sağ/düz şerit (`n_t_0`) sensörü 0; hepsi 1200–1500 sn. Şok ölçütleri: `zirve_kuyruk_sok`, `sok_alan_arac_sn` (runner), bozulma % ve toparlanma süresi (make_tables: 60 sn kayan ortalama, şoklu ≤ 1.1 × S0 + 1 araç).
   Not: summary_all.csv'deki eski S0 sabit/kural koşularında şok sütunları yok; deneyler.ps1 (test_all) hepsini yeniden üretir.
8. Ankara kavşağı (öğrenci kavşağı seçer, OSM indirir; netconvert ve talep için Claude Code yardım eder).
9. Analiz kodları **yazıldı** (`src/analysis/`, gerçek veriyle denendi). Kalan: makale (IEEE şablonu) ve sunum.

## Gelişim raporu
Teslim tarihi öğrenciye sorulacak (iki hafta sonra demişti). Minimum: ortam çalışıyor, sabit zamanlı 5 tohumlu tablo, repo güncel, en az 5 kaynak notu, Ankara kavşağı aktarıldı ya da planı net. Olursa iyi olur: kural tabanlı kontrol, GA'nın `evaluate` fonksiyonu, şok senaryolarının tasarımı.

## Kaynaklar
SUMO-RL (github.com/LucasAlegre/sumo-rl); Ault & Sharon, RESCO, NeurIPS 2021; Wei vd., A Survey on Traffic Signal Control Methods (arXiv:1904.08117); Rasheed vd., IEEE Access 2020; Haydari & Yılmaz (arXiv:2005.00935); Wei vd., Expert Systems with Applications 2022; Qadri vd., GA + SUMO simheuristic çalışması; SUMO belgeleri (sumo.dlr.de/docs).

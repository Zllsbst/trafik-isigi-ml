# ALGORITMA_SPEC.md: Uygulama şartnamesi (Claude Code için)

Proje: YMH453, Akıllı Trafik Işığı Kontrolü (Zülal Öz, 22290481).
Bu dosya **hedef tasarımı** anlatır. Repoda zaten kod var (`config.py`, `runner.py`, kural tabanlı, GA, Q-Learning, DQN, şoklar, analiz kodları). Bu yüzden:

1. Önce mevcut kodu ve `notes/algoritma_*.md` dosyalarını oku.
2. Bu şartnameyle karşılaştır ve **farkları madde madde listele** (ne uyuyor, ne eksik, ne çelişiyor).
3. Çalışan kodu körlemesine yeniden yazma. Yalnızca farkları kapat. Çelişkide öğrenciye sor.
4. Sayı uydurma. Bir değeri doğrulayamıyorsan "doğrulanmadı" diye yaz.

## 0. Bağlam ve zaman

- Teslime **yaklaşık 2 gün** var (bugün 13.12.2026). Öncelik: **çalışan, adil karşılaştırılmış, dürüstçe raporlanmış sonuçlar**. Süs ve ek özellikler sonra.
- Eğitim bu bilgisayarda (Windows), `libsumo` yok, TraCI soketi kullanılıyor. Tek simülasyon yaklaşık 11–16 sn. Komutlar `.\.venv\Scripts\python.exe` ile çalışır (bkz. CLAUDE.md).
- **Ankara KAPSAM DIŞI (öğrenci kararı, 13.12.2026).** Bütün sonuçlar mevcut hazır kavşakta (`2way-single-intersection`) üretilir. Ankara, OSM ve `netconvert` ile ilgili hiçbir iş yapma. Makale yazımı da şimdilik kapsam dışı. **Tek hedef: eğitimlerin ve test koşularının 2 gün içinde bitmesi, sonuçların `results/summary_all.csv` içinde olması.**
- Algoritmalar sıfırdan yazılır (NumPy / PyTorch). Hazır RL kütüphanesi (SB3, RLlib) kullanılmaz. SUMO-RL yalnızca simülasyon ortamıdır.
- Her algoritma için `notes/algoritma_<ad>.md` zaten var ya da yazılacak. Sade Türkçe, öğrenci final sınavında anlatabilmeli.

## 1. Ortak sözleşme (bütün yöntemler için aynı)

**Ortam.** Tek kavşak, `SumoEnvironment(single_agent=True)`. Aşağıdakileri koda sabit yazma, `config.py` ve ortamdan oku:
- Gözlem boyutu ve anlamı. (SUMO-RL varsayılan gözlemi README'ye göre `[faz one-hot, min_green bayrağı, şerit yoğunlukları, şerit kuyrukları]`. Öğrencinin raporuna göre 21 sayı = 4 + 1 + 8 + 8 olmalı. **`inspect_env` çıktısıyla doğrula**, tahmin etme.)
- Yeşil faz sayısı (4), her fazın hizmet verdiği şeritler, `delta_time`, `min_green`, `yellow_time`.
- **Faz–şerit eşlemesi** `inspect_env` çıktısından alınır. Sabit yazılmaz.

**Eylem.** "4 yeşil fazdan birini seç" (SUMO-RL yerleşik: sarı geçiş ve minimum yeşil ortam tarafından uygulanır). Hepsi öğrenen yöntemler için aynı.

**Tohumlar.**
- Eğitim: `TRAIN_SEEDS = 1..10`. Test: `TEST_SEEDS = 101..110`. GA uygunluğu: `GA_FIT_SEEDS = [1, 2, 3]`.
- Kodda `assert set(TEST_SEEDS).isdisjoint(TRAIN_SEEDS)`. Hiperparametre ayarı yalnızca eğitim tohumlarıyla yapılır. Test sonucuna bakıp ayar değiştirme.
- Her yöntem test tohumlarında **aynı rota ve aynı tohumla** çalışır (eşleştirilmiş karşılaştırma).
- Python, NumPy ve PyTorch tohumları koşu başına sabitlenir.

**Süre.** Bir simülasyon 3600 sn. Karar adımı `delta_time` sn.

**Ana ölçüt (sabit, tek tanım).** Öğrencinin zaten seçtiği "toplam bekleme" ölçütü (girişte bekleyen ve ağa girememiş araçlar dahil). Bunun nedeni: kuzey–güney kolları aşırı doygun, yalnızca ağa girip çıkan araçların ortalaması yanıltıcı olur (hayatta kalan yanlılığı). Aynı tanım GA uygunluğunda da kullanılır. Yardımcı ölçüt olarak araç başına ortalama bekleme ve `departDelay` ayrıca kaydedilir.

**Her koşu bir satır** `results/summary_all.csv` içine yazar: `senaryo, yontem, odul, tohum, <ölçütler>, git_commit, tarih`. Analiz kodları yalnızca bu dosyadan okur.

## 2. Baz yöntemler

### 2.1 Sabit zamanlı (mevcut kavşak programı)
Ağdaki `tlLogic` olduğu gibi. Zaten çalıştırıldı (10 tohum). **Not:** Kural tabanlı yöntem bunu %93 iyileştirdi. Bu, bazın bu talepte çok zayıf olduğunu gösteriyor. Hakem ilk bunu sorar. Bu yüzden 2.2'yi ekle.

### 2.2 Webster ile optimize edilmiş sabit program (EKLENECEK)
Webster (1958) yöntemi, ölçülen akımlardan sabit program hesaplar:
- Her faz `i` için kritik akım oranı `y_i = q_i / s_i` (q: o fazda gelen araç/sn, s: doygun akış).
- `Y = Σ y_i`, çevrim başına kayıp süre `L` (sarılar ve geçiş kayıpları).
- Optimum çevrim: `C0 = (1.5 L + 5) / (1 − Y)`. Eğer `Y ≥ 1` ise kavşak doygun, formül anlamsız; bu durumda çevrimi üst sınırda tut (örn. 120 sn) ve bunu raporda belirt.
- Yeşil paylaşım: `g_i = (C0 − L) · y_i / Y`, `min_green` ve üst sınırla kırp.
- `q_i` değerlerini rota dosyasından ya da eğitim tohumlarında ölçerek al. **Test tohumlarından alma.**
Bu yöntem ve GA, "optimize edilmiş sabit program" ailesidir. Makalede ikisi birlikte okunur.

### 2.3 Kural tabanlı kontrol (mevcut, onaylandı)
Her karar adımında: mevcut yeşil `min_green`'i doldurduysa, her yeşil faz için hizmet verdiği şeritlerdeki **duran araç sayısını** hesapla, en büyüğünü seç. Sık değişimi önlemek için eşik (histerezis): yeni faz, mevcut fazdan en az `margin` araç fazla bekletiyorsa geç. Parametreler `config.py`'de.

### 2.4 Rastgele politika (yalnızca sağlık kontrolü, makaleye girmez)
Rastgele eylem seçen politika. **Kural tabanlıdan kötü çıkmak zorunda.** Çıkmıyorsa ölçüm ya da ortamda hata vardır.

## 3. Genetik Algoritma (GA)

**Ne yapar:** Sabit bir yeşil süre programı arar. Sensör kullanmaz, çalışırken uyum sağlamaz.

**Birey:** `[g_1, ..., g_n]`, `n` = yeşil faz sayısı (ortamdan oku). Tam sayı, `ALT <= g_i <= UST` (varsayılan 5–60 sn, `min_green`'den küçük olamaz). Sarılar sabit kalır.

**Uygulama:** Verilen süreleri simülasyona uygula (`tlLogic` programını yazan `additional` dosyası ya da TraCI `setProgramLogic`). Seçtiğin yolu `notes/`'a yaz.

**Uygunluk:** `GA_FIT_SEEDS` üzerindeki ortalama **toplam bekleme** (bölüm 1'deki ana ölçüt). Düşük iyi. Aynı birey için sonucu önbellekte sakla (anahtar: birey demeti).

**Döngü (öğretici örnek `ga_ornek.py` ile aynı mantık):**
1. Başlangıç popülasyonu: rastgele bireyler + **sabit program** + **Webster programı** (iyi bir başlangıç noktası, GA'nın bunları geçip geçmediği görülsün).
2. Her nesil: uygunluk hesapla, sırala.
3. **Elitizm:** en iyi `ELIT=2` birey aynen sonraki nesle.
4. Kalan yerler: turnuva seçimi (k=3) ile iki ebeveyn, düzgün (gen bazlı) çaprazlama (olasılık 0.9), mutasyon (her gen 0.2 olasılıkla ±5 sn tam sayı, sınırlara kırp).
5. `NESIL` kez tekrarla.

**Parametreler:** Tam mod: popülasyon 20, nesil 30. **Hızlı mod (zaman darsa):** popülasyon 16, nesil 20. İkisinden hangisinin kullanıldığı makaleye yazılır.

**Hız:** Bireylerin değerlendirmesi birbirinden bağımsız. `multiprocessing` ile paralel çalıştır (çekirdek sayısı − 1). Her süreç ayrı `SumoEnvironment`, ayrı çıktı dosyası. Port çakışması olursa doğrula.

**Kayıt:** Her nesil en iyi/ortalama uygunluk, en iyi birey → `results/ga_yakinsama.csv`. Checkpoint her nesilde, `--resume` ile devam.

**Çıktı:** En iyi bireyin test tohumlarındaki sonucu (GA bunları hiç görmez).

**Testler:** (a) Elitizm yüzünden en iyi uygunluk nesiller boyunca artmamalı. (b) En iyi birey sabit ve Webster programından kötüyse bunu açıkça logla. (c) Uygunluk için kullanılan tohumlar test tohumlarıyla kesişmemeli.

## 4. Q-Learning (tablo tabanlı)

**Durum ayrıklaştırma (500–2000 durum hedefi):**
- Mevcut faz (n_faz değer).
- Her yeşil fazın hizmet verdiği şerit grubunun **kuyruk düzeyi**, 4 kutuya bölünür.
- (İsteğe bağlı) `min_green` bayrağı (2 değer).
- Örnek: 4 faz × 4^4 kuyruk kutusu = 1024 durum (bayrakla 2048).
- **Kutu eşikleri tahmin edilmez.** Gözlemdeki kuyruk değerleri SUMO-RL'de normalize gelir. Eğitim tohumlarında kural tabanlı koşudan gözlemleri topla, kuyruk dağılımının yüzdeliklerinden (örn. 25/50/75) eşikleri hesapla, `config.py`'ye yaz ve notlara kaydet.

**Eylem:** Bölüm 1'deki 4 faz seçimi.

**Güncelleme (her adım):**
`Q[s,a] += alpha * (r + gamma * max_a' Q[s',a'] − Q[s,a])`
- Simülasyon süresi dolduğunda bölüm **kesilmiş (truncated)**, gerçek bir bitiş değil. Bu yüzden son geçişte de `max Q[s']` ile bootstrap yap (terminal gibi sıfırlama).
- Başlangıç `Q = 0`.

**Keşif:** epsilon-greedy. `epsilon` 1.0 → 0.05, ilk bölümlerin %70'inde doğrusal azalma, sonra 0.05 sabit.

**Başlangıç parametreleri:** `alpha=0.1`, `gamma=0.95`, 100 bölüm (aşağıya bak). `alpha` ve `epsilon` için küçük duyarlılık denemesi (iki değer) yalnızca eğitim tohumlarıyla, zaman kalırsa.

**Bölüm sayısı:** 100 bölüm minimum. **Öğrenme eğrisi hâlâ yükseliyorsa** 150'ye çıkar. Kararı eğriye göre ver, elle uydurma.

**Değerlendirme:** Her 10 bölümde bir, `epsilon=0` ile (öğrenme kapalı) eğitim tohumlarında kısa bir değerlendirme koşusu yap. Öğrenme eğrisi bu değerlendirmeden çizilir (eğitimdeki keşifli koşudan değil).

**Kayıt:** Q tablosu `results/models/q_<odul>_<tohum>.pkl`. Ziyaret edilen durum oranı loglanır (tablonun ne kadarı kullanılıyor).

**Ödül:** Bölüm 6'daki üç tanımın her biri için ayrı eğitim. **Her ödül için en az 3 bağımsız eğitim tohumu** (öğrenmenin kendi gürültüsünü görmek için; zaman darsa 2). Test sırasında her eğitim tohumunun modeli 10 test tohumunda çalışır.

## 5. DQN

**Fark:** Q tablosu yerine sinir ağı. Durum olarak **ham (normalize) gözlem vektörü** (ayrıklaştırma yok).

**Ağ:** `girdi → 64 → 64 → eylem sayısı`, ReLU. Çıktı her eylemin Q değeri.

**Bileşenler (Mnih ve ark. 2015'in çekirdeği):**
- **Deneyim tekrarı:** `(s, a, r, s', bitti_mi)` tamponu, kapasite 50 000, rastgele minibatch (64).
- **Hedef ağ:** Ana ağın kopyası, her 500 adımda bir güncellenir (sert güncelleme).
- **Kayıp:** Huber, gradyan kırpma 10. Optimizer Adam, `lr = 1e-3`.
- **Hedef:** `y = r + gamma * max_a' Q_hedef(s', a')`, bölüm kesilme ile bittiyse bootstrap ET (Q-Learning'deki aynı kural).
- `gamma = 0.95`. Öğrenme, tamponda en az 1000 geçiş olunca başlar. Her ortam adımında 1 güncelleme.
- **Keşif:** epsilon 1.0 → 0.05, toplam adımların ilk %50'sinde doğrusal.
- **Ödül ölçeği:** Ödülleri büyük değerlerden korumak için sabit bir ölçekle böl (ölçeği `config.py`'de ve notlarda belirt). Ölçek her ödül için aynı mantıkla seçilir.

**Bölüm sayısı:** 100, eğri yükseliyorsa 150. Değerlendirme ve kayıt Q-Learning ile aynı (her 10 bölümde greedy değerlendirme, checkpoint `results/models/dqn_<odul>_<tohum>.pt`, `--resume`).

**Not:** Vanilla DQN (Double/Dueling ekleme yok). Eklersen bunu yapılandırma bayrağı yap, ana sonuçlar vanilla ile.

## 6. Ödül tanımları (Q-Learning ve DQN için aynı üçü)

Her biri **kendi kodunda** hesaplanır ya da yerleşik olanın ne yaptığı doğrulanır. İşaret kuralı: **trafik kötüleştikçe ödül azalır.**

| Ad | Tanım | Not |
|---|---|---|
| `bekleme_farki` | `r = önceki_toplam_bekleme − şimdiki_toplam_bekleme` | Bekleme azalınca pozitif. SUMO-RL'nin "diff-waiting-time" fikriyle aynı. |
| `kuyruk` | `r = −(girişteki duran araç sayısı toplamı)` | Literatürde en yaygın ödüllerden biri. |
| `basinc` | `basınç = Σ(giriş şeritlerindeki araç) − Σ(çıkış şeritlerindeki araç)`, `r = −basınç` | PressLight / MaxPressure geleneği. Yerleşik fonksiyonun işaretini **güvenme**, kendin yaz ve testle. |

**Zorunlu işaret testi:** Aynı durumdan, giriş şeritlerine kasıtlı olarak daha fazla bekleyen araç koyunca üç ödül de **azalmalı**. Bu test geçmeden eğitim yok.

(Eski planda "toplam bekleyen araç sayısı" üçüncü ödüldü. Kuyruk ödülüne çok yakın olduğundan basınçla değiştirildi. Öğrenci kararı: bölüm 12.)

## 7. Senaryolar

`config.py` içinde tanımlı. Rota dosyalarına dokunmak yerine mümkünse SUMO'nun talep ölçekleme seçeneğini kullan (`sumo --help` ile seçenek adını ve etkisini doğrula).

**Talep seviyeleri.** Mevcut `vhvh` talebi kuzey–güney kolunu kilitliyor. Bu "ne boş ne kilitli" kuralına uymuyor. Çözüm: sabit zamanlı programı birkaç ölçekte (örn. 0.5, 0.7, 0.85, 1.0) çalıştır. Her ölçekte `departDelay` ve girişte bekleyen araç sayısına bak.
- **Az:** kavşak rahat.
- **Normal:** sabit zamanlıda kuyruklar oluşuyor ama girişte birikme yok ya da çok az. **Ana karşılaştırma bu seviyede yapılır.**
- **Yoğun:** orijinal talep (kilitlenmeye yakın).
Seçilen ölçekler ve gerekçesi `notes/talep_seviyeleri.md` dosyasına yazılır. Talep sayıları gerçek veriye dayanmıyor, makalede "varsayım" diye etiketle.

**Şoklar (yalnızca test, eğitimde görülmez). Zaman penceresi: 1200–1500. sn.**
- **S1 Ani artış:** tüm kollarda talep ×2.
- **S2 Tek kolda yığılma:** bir kolda talep ×3. Kolu, normalde en az yüklü kollardan biri seç ve seçimi kaydet.
- **S3 Sensör arızası:** Yöntemin **gördüğü** gözlemde `k` şeridin kuyruk/yoğunluk değeri 0'a çekilir (gerçek trafik değişmez, ödül ve ölçüm gerçek durumdan hesaplanır). `k ∈ {0, 2, 4, 8}` (8 = tüm şeritler kör) **kırılma noktası analizi** için. Sabit, Webster ve GA sensör kullanmadığı için S3'ten etkilenmez; bunlar için S3 sonucu normal sonuçla aynıdır, tekrar koşmaya gerek yok, tabloya aynı değer yazılır.
  - Arızayı gözlem sarmalayıcısı olarak yaz (`SensorFault`). Kural tabanlı ve öğrenen politikaların gördüğü her şeyden geçsin.
- **S4 Şerit kapanması:** Yalnızca zaman kalırsa.

## 8. Deney matrisi ve süre bütçesi

**Konfigürasyonlar (10):** sabit, Webster, kural tabanlı, GA, Q×3 ödül, DQN×3 ödül.
**Senaryolar:** normal, S1, S2 (hepsi 10 konfigürasyon × 10 test tohumu = 300 koşu). S3: sensör kullanan 7 konfigürasyon × 3 arıza düzeyi (k=2,4,8) × 10 tohum = 210 koşu. k=0 normal senaryodur. Toplam yaklaşık **510 test koşusu**.

Süre tahminleri (**tahmin**, tek simülasyon 13 sn varsayımıyla, öğrencinin ölçtüğü 11–16 sn aralığının ortası):
- Test koşuları: 510 × 13 sn ≈ 1,8 saat sıralı. 3 süreçle ≈ 35–45 dk.
- Q-Learning eğitimi: 3 ödül × 100 bölüm ≈ 65 dk (eğitim tohumu çoğaltılırsa orantılı artar).
- DQN eğitimi: aynı sayıda bölüm, ek ağ güncellemesi yüzünden ~%20–50 uzun olabilir.
- GA: tam mod ≈ 900 simülasyon ≈ 3,2 saat sıralı (önbellek ve paralellikle düşer); hızlı mod yaklaşık yarısı.
- Öğrencinin hazır `deneyler.ps1` betiği ≈ 3–3,5 saat diyor. **İlk iş:** betiğin bu matrisle uyumlu olup olmadığını kontrol et, farkları raporla.

**Akşam koşusu kuralı:** Kuyruk betiği bir iş hata verirse loglayıp sonrakine geçsin, her iş checkpoint alsın, çıktılar dosyaya yazılsın.

## 9. Ölçütler ve istatistik

Her koşuda kaydedilir:
- **Ana:** toplam bekleme (girişte bekleyenler dahil).
- **Yardımcı:** araç başına ortalama bekleme, en uzun bekleme, geçen araç sayısı, ortalama ve en yüksek duran araç, `departDelay` ortalaması, CO2 ve yakıt (birim mg; SUMO belgesinden **bir kez teyit et**).
- **Adalet:** kol başına ortalama bekleme (en iyi ve en kötü kol arasındaki fark), en uzun bekleyen araç.
- **Dayanıklılık (şok senaryolarında):**
  - *Zirve kuyruk:* şok penceresindeki en yüksek duran araç sayısı.
  - *Bozulma:* `(şoklu − normal) / normal`, aynı tohum eşleştirmesiyle.
  - *Toparlanma süresi:* Şok bitişinden sonra, duran araç sayısı (60 sn hareketli ortalama) aynı tohumun normal senaryodaki ortalamasının %110'una inip 60 sn boyunca orada kaldığı ilk an. Simülasyon bitene kadar olmazsa **"sansürlü"** (toparlanamadı) diye kaydet, sayı uydurma.
  - *Şok penceresi toplam bekleme* (eğri altı alan).
- **Zaman serisi:** Şok senaryolarında her adımda duran araç sayısı, `results/timeseries_*.csv`.

**İstatistik:** Ortalama ± %95 güven aralığı (n=10, t dağılımı). Yöntemleri aynı tohumlar üzerinden **eşleştirilmiş** karşılaştır (Wilcoxon işaretli sıra). Sabit ve Webster'e göre yüzde iyileşme raporla. Çok sayıda karşılaştırma var, p değerlerini "keşif niteliğinde" diye ifade et ya da Holm düzeltmesi uygula. Ödül başına birden fazla eğitim tohumu varsa, eğitim tohumları arası değişkenliği de (en iyi, ortalama, en kötü model) göster, yalnızca en iyi modeli seçip raporlama.

## 10. Doğrulama testleri (koşulardan ÖNCE geçmeli)

1. Aynı yöntem ve tohumla iki koşu **birebir aynı** ölçütleri vermeli (determinizm).
2. Rastgele politika, kural tabanlıdan kötü olmalı.
3. Ödül işaret testi (bölüm 6).
4. Test ve eğitim tohumları kesişmiyor (assert).
5. Q-Learning durum sayısı hedef aralıkta (500–2000), kutu eşikleri eğitim verisinden hesaplanmış.
6. GA: en iyi uygunluk nesiller boyunca artmıyor, sabit ve Webster programları başlangıç popülasyonunda.
7. Ölçüt tutarlılığı: toplam bekleme girişte bekleyen araçları içeriyor, `departDelay` ayrıca raporlanıyor.
8. Şok senaryoları gerçekten uygulanıyor: S1 zaman penceresinde gelen araç sayısı normalin yaklaşık iki katı (kontrol et), S3'te gözlem sarmalayıcı değerleri sıfırlıyor, ortam fiziği değişmiyor.
9. Duman testi: her algoritma 1–2 kısa bölümle hatasız çalışıyor.

## 11. Onay kapısı (hızlı)

Öğrenci zaman sıkıntısında. Tek turda şunu hazırla:
1. `notes/algoritma_*.md` dosyalarının **tek sayfalık özeti** (her algoritma için 5–8 satır: ne yapar, durum/eylem/ödül, hiperparametreler, hangi dosya).
2. Bölüm 12'deki açık kararlara önerilen cevaplarla öğrenciye **tek mesajda** sor.
3. Onay gelince akşam koşusunu başlat. Onaydan önce yalnızca duman testi.

## 12. Açık kararlar (önerilen cevaplarla, öğrenci kesinleştirir)

| Karar | Öneri | Gerekçe |
|---|---|---|
| Eylem: "4 fazdan birini seç" | Evet | Ortamın yerel eylemi. Eylem uzayı tasarımı literatürde ayrıca önemli bulunuyor (ICAPS 2020 rehberi). |
| Üçüncü ödül basınç | Evet | Literatürde kuyruk ve basınç sık karşılaştırılıyor. "Toplam bekleyen araç" kuyruğa çok yakın. |
| 100 bölüm yeterli mi | Başla, eğriye bak | Greedy değerlendirme eğrisi hâlâ yükseliyorsa 150'ye çık. |
| GA uygunluğu toplam bekleme | Evet | Hayatta kalan yanlılığını önler, ana ölçütle tutarlı. |
| Rota: `vhvh` | Normal seviyeyi ölçek kalibrasyonuyla belirle, `vhvh`'ı "yoğun" yap | Bölüm 7. |
| Webster baz | Ekle | Zayıf baz eleştirisini önler. |
| Ankara | Kapsam dışı (kesin) | Süre yok. Makalede "gelecek çalışma". |

## 13. Makale çerçevesi ve yenilik iddiaları

Önemli: Pekiştirmeli öğrenmenin talep artışı, kaza ve sensör arızasında dayanıklılığı literatürde zaten incelenmiş (örneğin arXiv:1904.08353, arXiv:2506.13836). **"İlk kez dayanıklılığı ölçtük" diye yazma.** Aşağıdaki iddialar daha dar ve bu deneylerle kanıtlanabilir. Sonuçlar iddiayı desteklemezse bunu da yaz (negatif bulgu geçerli).

- **İddia A, sensör arızasında kırılma noktası:** Sensör kullanan kontrolcüler (kural tabanlı, Q-Learning, DQN) arıza düzeyi `k` arttıkça bozulurken, sensörsüz optimize sabit program (GA, Webster) etkilenmez. Hangi `k`'dan sonra öğrenen kontrolcü sensörsüz GA programının altına düşüyor? (S3, k ∈ {0,2,4,8})
- **İddia B, ödül × şok etkileşimi:** Normal trafikte benzer sonuç veren ödül tanımları, eğitimde görülmemiş şokta ayrışıyor mu? (3 ödül × S1/S2)
- **Çerçeve C, öğrenmenin gerekliliği:** Basit kural bazı koşullarda öğrenen yöntemlerle rekabet edebiliyor. Hangi koşulda öğrenen yöntem kuralı gerçekten geçiyor? (RESCO gibi çalışmalar da Greedy ve Max Pressure'ı baz alıyor.)
- Tamamlayıcı: toparlanma süresi, emisyon ve adalet ölçütlerinin şok senaryolarında birlikte raporlanması.

**Kapsam notu (dürüstlük):** Hazır kavşak ve **varsayılan talep** kullanılıyor. Kavşak "temsili dört kollu ışıklı kavşak" olarak anlatılacak. Makalede "Ankara" iddiası yok. Makale yazımı sonra yapılacak, bu şartnamenin konusu değil. Claude Code makale yazmaz, yalnızca sonuç tabloları ve şekilleri üretir.

## 14. İki günlük plan

**Gün 1 (bugün)**
1. Commit ve push (30+ dosya yalnızca yerelde).
2. Mevcut kod ile bu şartname arasındaki farkları çıkar.
3. Talep seviyelerini kalibre et (bölüm 7), Webster bazını ekle.
4. Doğrulama testleri (bölüm 10), duman testleri.
5. Tek sayfalık özet + bölüm 12 kararları → öğrenci onayı.
6. **Akşam: eğitim koşusunu başlat** (GA, Q×3, DQN×3). İlk 10–15 dk logu izle.

**Gün 2**
1. Sabah: eğitimleri kontrol et, bozuk koşuları tekrarla, öğrenme eğrilerine bak.
2. Test koşuları (normal, S1, S2, S3).
3. Tablolar ve grafikler (`make_figures.py`, `make_tables.py`).
4. Bitiş kontrolü: `summary_all.csv` tam mı (bölüm 8'deki satır sayıları), eksik koşu var mı. Eksikleri tekrarla.
5. Makale ve sunum bu aşamada **yazılmaz**. Öğrenci sonra yazar.

**Zaman yetmezse sırayla kes:** S3'te k düzeyi 4→2, ödül başına eğitim tohumu 3→2, GA hızlı mod, DQN 3 ödül→2 ödül (kuyruk ve basınç), S4 ve şokla yeniden eğitim.
**Kesilmeyecekler:** 5 yöntem ailesi, normal talep seviyesi, en az S1 ya da S2 şoku, Webster bazı, test tohumlarının ayrılığı, dürüst raporlama.

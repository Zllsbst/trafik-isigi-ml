# Genetik Algoritma (GA)

**Kod:**
- `src/agents/ga.py`
  - `GeneticAlgorithm` sınıfı: GA'nın kendisi.
  - `GAFixedController` sınıfı: bulunan sürelerle ışığı çalıştırır.
  - `read_green_durations()` fonksiyonu: ağ dosyasındaki mevcut süreleri okur.
- `src/ga_train.py`: GA koşusunu başlatan script.

## Ne yapıyor?
Işık yine **sabit zamanlı** çalışıyor, yani trafiğe bakmıyor. Farkı, yeşil sürelerin elle değil GA ile seçilmesi. Soru şu: "Bu trafik için en iyi sabit program hangisi?"

- **Birey (kromozom):** dört yeşil fazın süresi. Örneğin mevcut program `[33, 6, 33, 6]` sn:
  - Kuzey–Güney düz: 33 sn
  - Kuzey–Güney sola: 6 sn
  - Doğu–Batı düz: 33 sn
  - Doğu–Batı sola: 6 sn
  - Sarılar (2 sn) değişmiyor.
- **Uygunluk (bireyin ne kadar iyi olduğu):** O programla 3600 sn simülasyon yapılıyor ve **ortalama toplam bekleme** ölçülüyor (bekleme + ağa girişte bekleme, bütün araçlar). Bu, eğitim tohumları 1, 2 ve 3'te ayrı ayrı yapılıp ortalaması alınıyor. **Küçük olan daha iyi.**
  - Girişte bekleme de sayılıyor. Böylece GA, kavşağı kilitleyip ölçüyü iyi gösteren bir program seçemez.

## Bir nesil nasıl oluşuyor?
1. **Elitizm:** En iyi 2 birey değişmeden sonraki nesle geçiyor. Böylece en iyi çözüm hiç kaybolmuyor.
2. **Turnuva seçimi:** Rastgele 3 birey seçiliyor, aralarındaki en iyisi ebeveyn oluyor. Bu iki kez yapılıyor ve iki ebeveyn elde ediliyor.
3. **Çaprazlama (gen bazlı):** %90 olasılıkla çocuk, her faz süresini yazı-tura atarak iki ebeveynden birinden alıyor. Kalan %10'da birinci ebeveynin kopyası oluyor.
4. **Mutasyon:** Çocuğun her faz süresi %20 olasılıkla 1–5 sn artıyor ya da azalıyor. Süreler 5–60 sn aralığının dışına çıkamıyor.
5. Popülasyon 20 bireye ulaşana kadar 2–4 tekrarlanıyor.

**Başlangıç popülasyonu:** Mevcut program `[33, 6, 33, 6]`, **Webster programı** `[12, 6, 5, 5]` (`src/webster.py`) ve 18 rastgele birey. İkisinin popülasyona konması ve elitizm, GA'nın en kötü ihtimalle ikisinin iyisini bulmasını garanti ediyor. Bitince en iyi birey ikisinden kötüyse log açıkça uyarır.

**Hızlı mod** (`--hizli`): popülasyon 16, nesil 20 (zaman yetmezse). Yakınsama kaydı: `results/ga_yakinsama.csv`.

**Aynı birey iki kez simüle edilmiyor:** Sonuçlar önbellekte tutuluyor, çünkü aynı tohumda aynı program her zaman aynı sonucu veriyor.

## Neden seçildi?
- Yeşil süreleri ayarlamak, sabit zamanlı kontrolde gerçek hayatta yapılan iş. GA bunu otomatik yapıyor.
- Literatürde GA + SUMO ile sinyal süresi optimizasyonu yaygın (Qadri vd.).
- **Daha adil bir baz yöntem sağlıyor.** Mevcut sabit program bu trafiğe uymuyor: iki yöne eşit yeşil veriyor, talep ise 4 kat farklı. GA'nın bulduğu program "iyi ayarlanmış sabit zamanlı" olarak öğrenen yöntemlerle karşılaştırılacak.
- Sensör kullanmıyor. Bu yüzden S3 sensör arızasından etkilenmez. Ama trafiğe anlık tepki de veremez; S1 ve S2 şoklarında bunun bedeli görülecek.

## Ayarlar (hiperparametreler)
| Ad | Değer | Anlamı |
|---|---|---|
| `pop_size` | 20 | Her nesildeki birey sayısı |
| `generations` | 30 | Nesil sayısı |
| `low` / `high` | 5 / 60 sn | Yeşil süre alt / üst sınırı |
| `tournament` | 3 | Turnuvaya katılan birey sayısı |
| `crossover_rate` | 0,9 | Çaprazlama olasılığı |
| `mutation_rate` | 0,2 (`config.GA_MUTATION_RATE`) | Her genin mutasyona uğrama olasılığı |
| `mutation_step` | 5 sn | Mutasyonda en fazla değişim |
| `elitism` | 2 | Doğrudan sonraki nesle geçen en iyi birey sayısı |
| uygunluk tohumları | 1, 2, 3 | Yalnızca eğitim tohumları (`config.GA_FITNESS_SEEDS`) |
| GA rastgelelik tohumu | 0 | Koşu tekrar üretilebilsin diye (`config.GA_RNG_SEED`) |

Bütün sayılar şartnamedeki değerler (`ALGORITMA_SPEC.md` bölüm 3; mutasyon 0,2). Test tohumları (101–110) GA sırasında hiç kullanılmıyor.

## Kontroller (duman testi, 2026-12-02)
- **Süreler gerçekten uygulanıyor:** `[10, 5, 20, 5]` verildiğinde ışık 10 / 2 / 5 / 2 / 20 / 2 / 5 / 2 sn döngüsünde çalıştı. İlk yeşil yalnızca bir kez 11 sn sürdü; bu, başlangıçtaki 1 sn'lik adımdan geliyor.
- **Eski sonuç birebir tekrarlanıyor:** `[33, 6, 33, 6]` ile tohum 1 sonucu 287.57 sn. Bu, sabit zamanlı yöntemin aynı tohumdaki sonucuyla birebir aynı.
- **4 birey × 1 nesil × 1 tohum:** hatasız çalıştı, 35 sn sürdü.
- **Rastgele 18 programla tohum 1:** uygunluk 97.6 sn ile 1121 sn arasında değişti. Yani program seçimi sonucu çok etkiliyor ve GA'nın bulacağı şey var. Bu denemede en iyi rastgele program `[41, 35, 9, 6]` oldu (97.6 sn), yani Kuzey–Güney'e uzun yeşil.

## Süre tahmini
- **Paralel çalışma:** 10 süreç saniyede ~0,28 koşu bitiriyor. 19 süreçte her koşu yaklaşık 2 kat yavaşladığı için toplam hız düşüyor (~0,21 koşu/sn). Bu yüzden `config.N_PROCESSES = 10` yapıldı.
- **Bir nesil:** 20 birey × 3 tohum = 60 simülasyon. Önbellekteki bireyler düşünce ~54 simülasyon kalıyor, bu da ~3–3,5 dakika.
- **Tam koşu (30 nesil):** yaklaşık **1,5–2 saat**.
- **Kesinti:** Her nesilden sonra `results/models/ga_checkpoint.json` kaydediliyor. Koşu kesilirse `--resume` ile kaldığı yerden devam ediyor. Koşu bittikten sonra checkpoint temizlikte silindi; `--resume`, `ga_best.json` varsa GA'yı yeniden koşmaz.

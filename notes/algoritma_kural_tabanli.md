# Kural tabanlı kontrol

**Kod:** `src/agents/rule_based.py`, sınıf `RuleBasedController`. Kararı `act()` fonksiyonu veriyor. `reset()` ise koşu başında hangi şeridin hangi fazda yeşil aldığını çıkarıyor.

## Nasıl çalışıyor?
Işık her 5 saniyede bir karar veriyor. Her kararda şu üç kural sırayla uygulanıyor:

1. **Minimum yeşil:** Şu anki yeşil henüz 5 saniyeyi doldurmadıysa (2026-12-13'e kadar 10 sn) ışık değişmez. Amaç, ışığın çok sık değişip sarıda zaman kaybetmesini önlemek. Her değişimde 2 saniye sarı yanıyor.
2. **Maksimum yeşil:** Şu anki yeşil 60 saniyeyi geçtiyse ve başka bir yönde bekleyen araç varsa, ışık o yönlerden kuyruğu en uzun olana geçer. Amaç, kalabalık bir yön yüzünden diğer yönlerin hiç yeşil alamamasını önlemek (adalet).
3. **En uzun kuyruk:** Diğer bütün durumlarda ışık, kuyruğu en uzun olan faza geçer. Kuyruklar eşitse ya da hiç kuyruk yoksa mevcut faz devam eder.

**Faz kuyruğu:** Bir fazın kuyruğu, o fazda yeşil alan şeritlerdeki kuyrukların toplamıdır. Bu kavşakta:

| Faz | Yeşil alan şeritler |
|---|---|
| Faz 0 | Kuzey ve Güney'in sağ/düz şeritleri (`n_t_0`, `s_t_0`) |
| Faz 1 | Kuzey ve Güney'in sola dönüş şeritleri (`n_t_1`, `s_t_1`) |
| Faz 2 | Doğu ve Batı'nın sağ/düz şeritleri (`e_t_0`, `w_t_0`) |
| Faz 3 | Doğu ve Batı'nın sola dönüş şeritleri (`e_t_1`, `w_t_1`) |

Bu eşleşme koda elle yazılmadı, ışığın kendi tanımından okunuyor.

## Neden seçildi?
- En basit "trafiğe bakan" yöntem. Sabit zamanlı kontrol trafiğe hiç bakmıyor. Öğrenen yöntemler ise trafiğe bakıyor ama karmaşık.
- Bu yöntem ikisinin arasında bir ölçü taşı oluyor. Q-Learning ya da DQN bu basit kuralı geçemiyorsa, öğrenmenin bir işe yaramadığını gösterir.
- Literatürde de "en uzun kuyruğa yeşil" (Max Pressure / Longest Queue First benzeri) yaygın bir karşılaştırma yöntemi.

## Durum / eylem / ödül
- **Durum (ne görüyor):** SUMO-RL gözlemindeki şerit kuyruk değerleri. Her değer 0 ile 1 arasında; o şeritte duran araç sayısının şeride sığabilecek araç sayısına oranı.
  - Bilerek gözlemden okunuyor. S3 sensör arızası senaryosunda bu yöntem de bozuk gözlemi görür ve öğrenen yöntemlerle aynı koşulda karşılaştırılır.
- **Eylem:** Hangi yeşil fazın yanacağı (4 seçenek). Faz değişirse SUMO-RL araya kendisi 2 saniye sarı koyar.
- **Ödül:** Yok. Bu yöntem öğrenmiyor, eğitim de gerekmiyor.

## Ayarlar (hiperparametreler)
| Ad | Değer | Anlamı |
|---|---|---|
| `min_green` | 5 sn (2026-12-13'e kadar 10 sn) | Bir faz en az bu kadar yeşil kalır; Seçenek A ile bütün yöntemlerde ortak |
| `max_green` | 60 sn | Başka yönde bekleyen varsa bir faz en fazla bu kadar yeşil kalır |
| karar aralığı | 5 sn | SUMO-RL'nin `delta_time` değeri, bütün yöntemlerde aynı |

Kararlar 5 saniyede bir verildiği için ölçülen yeşil süreler 5 sn'nin katlarına yakın çıkar. (Eski ayarda, min_green
10 sn iken, gerçekte en kısa yeşil yaklaşık 13 sn oluyordu. Seçenek A, 2026-12-13: en kısa yeşil bütün yöntemlerde 5 sn,
en uzun 60 sn; ayrıntı `notes/algoritma_qlearning.md` "Seçenek A" bölümü. İlk koşunun sonuçları
`results/arsiv/ilk_kosu_esitsiz_sinirlar/`.)

Bu değerler ayar yapılmadan seçildi. Ayar yapılacaksa yalnızca eğitim tohumlarıyla (1–10) yapılmalı.

## Duman testi (ESKİ KOŞU, ARŞİV: eski talep tanımı vhvh ölçek 1,0 ve min yeşil 10 sn; makalede kullanılmaz)
(eğitim tohumu 1, vhvh, 3600 sn, tek koşu)
| Ölçüt | Sabit zamanlı | Kural tabanlı |
|---|---|---|
| Geçen araç | 2093 | 2470 |
| Ağa giremeyen araç | 346 | 0 |
| Ortalama bekleme, yalnızca bitirenler (sn) | 66.4 | 19.1 |
| **Ortalama toplam bekleme (sn)** | **287.6** | **19.6** |
| Ortalama duran araç | 41.5 | 13.1 |
| Kollar arası bekleme farkı (sn) | 338.9 | 26.9 |
| En uzun kırmızı (sn) | 45 | 77 |
| Toplam CO2 (mg) | 4.04e8 | 2.69e8 |

**Yorum:** Kural tabanlı yöntem neredeyse bütün ölçütlerde çok daha iyi. Bunun nedeni, sabit programın Kuzey–Güney ile Doğu–Batı'ya eşit yeşil vermesi; oysa vhvh talebinde Kuzey–Güney 4 kat daha kalabalık.

Tek kötüleşen ölçüt en uzun kırmızı süre (45 sn'den 77 sn'ye çıkıyor). Az trafikli yönler bazen daha uzun bekliyor. Bu bir adalet bedeli ve makalede ayrıca yazılmalı.

Bu sonuç **tek bir eğitim tohumuna** dayanıyor. Asıl karşılaştırma aşağıda, 10 test tohumuyla.

## Test sonucu (ESKİ KOŞU, ARŞİV: onaylandı 2026-12-02; eski talep tanımı vhvh ölçek 1,0, min yeşil 10 sn; makalede kullanılmaz, güncel sonuç paper/tables/)
(S0 normal, vhvh, test tohumları 101–110)
Ortalama ± %95 güven aralığı (t dağılımı, n=10). Karşılaştırma aynı tohumlar üzerinden eşleştirilmiş, Wilcoxon işaretli sıra testi (tam hesap) ile yapıldı.

| Ölçüt | Sabit zamanlı | Kural tabanlı | Değişim | p |
|---|---|---|---|---|
| **Ortalama toplam bekleme (sn)** | 291.0 ± 2.1 | 20.4 ± 0.4 | −93.0% | 0.002 |
| Ortalama bekleme, yalnızca bitirenler (sn) | 67.1 ± 0.7 | 19.7 ± 0.4 | −70.6% | 0.002 |
| Ortalama zaman kaybı (sn) | 80.9 ± 0.8 | 30.2 ± 0.7 | −62.7% | 0.002 |
| Geçen araç | 2091 ± 2 | 2468 ± 2 | +18.0% | 0.002 |
| Ağa giremeyen araç | 348 | 0 | | |
| Ortalama duran araç | 41.8 ± 0.4 | 13.6 ± 0.3 | −67.4% | 0.002 |
| En çok duran araç | 65.0 ± 1.0 | 25.7 ± 1.1 | −60.5% | 0.002 |
| Toplam CO2 (mg) | 4.05e8 | 2.73e8 | −32.6% | 0.002 |
| Toplam yakıt (mg) | 1.31e8 | 8.86e7 | −32.6% | 0.002 |
| Kollar arası bekleme farkı (sn) | 342.9 ± 3.5 | 27.5 ± 1.0 | −92.0% | 0.002 |
| En uzun toplam bekleme (sn) | 2255 ± 15 | 234 ± 11 | −89.6% | 0.002 |
| En uzun kırmızı (sn) | 45 | 77 | +71.1% | 0.002 |

- p = 0.002, 10 tohumla ulaşılabilecek en küçük değer. Anlamı: 10 tohumun hepsinde fark aynı yönde çıktı, yani fark tohum gürültüsünden çok büyük.
- CO2 ve yakıt, kural tabanlıda %18 daha fazla araç geçmesine rağmen %33 daha az. Sebebi: araçlar daha az durup kalkıyor.
- Tek kötüleşen ölçüt en uzun kırmızı süre (her tohumda 77 sn). Az trafikli Doğu–Batı yönü zaman zaman daha uzun bekliyor, ama bu yöndeki ortalama bekleme yine düşük.
- Dikkat: Bu kadar büyük fark büyük ölçüde sabit programın vhvh talebine uymamasından geliyor (eşit yeşil, 4 kat farklı talep). Makalede "sabit zamanlı kontrol kötü ayarlanmış" eleştirisi gelebilir. Daha adil bir baz için GA'nın bulacağı en iyi sabit program ikinci bir sabit zamanlı karşılaştırma olarak kullanılabilir.

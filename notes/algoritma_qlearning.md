# Q-Learning (tablo tabanlı)

**Kod:**
- `src/agents/qlearning.py`, sınıf `QLearningAgent`:
  - `state()`: gözlemi durum numarasına çevirir.
  - `act()`: eylem seçer.
  - `learn()`: Q tablosunu günceller.
  - `save()` / `load()`: tabloyu kaydeder ve yükler.
- `src/agents/common.py`: gözlemin parçalarını okur (`ObsLayout`) ve ε'u hesaplar (`linear_epsilon`).
- `src/train_rl.py`: eğitim. `src/test_all.py`: test.

## Nasıl çalışıyor?
Işık her 5 saniyede bir şunu soruyor: "Bu durumda hangi fazı yakarsam ileride en az bekleme olur?"

Q-Learning bunun cevabını bir **tabloda** tutuyor:
- **Satırlar:** durumlar.
- **Sütunlar:** eylemler (hangi faz yansın).
- **Hücreler:** o durumda o eylemi seçmenin ne kadar iyi olduğu (Q değeri).

Başta tablonun tamamı 0. Işık denedikçe ve sonucunu gördükçe tablo dolar.

**Güncelleme kuralı (her 5 sn'de bir):**

`yeni Q = eski Q + α × (ödül + γ × sonraki durumdaki en iyi Q − eski Q)`

Anlamı: Tahminini, "aldığım ödül + bundan sonra alabileceğim en iyi şey" değerine doğru biraz (α kadar) kaydır.

**Keşif (ε-açgözlü):**
- ε olasılıkla rastgele bir faz denenir. Bu keşiftir: daha önce denenmeyen bir şeyin daha iyi olup olmadığını öğrenmek için.
- Geri kalan durumlarda tablodaki en iyi faz seçilir.
- ε eğitimin başında 1 (hep rastgele). İlk %70 bölümde doğrusal olarak 0,05'e iner ve orada kalır (şartname bölüm 4).
- **Testte ε = 0** ve öğrenme kapalı.

## Durum / eylem / ödül
- **Durum:** üç parçadan oluşuyor:
  1. Şu an hangi faz yeşil (4 seçenek)
  2. Minimum yeşil süresi doldu mu (2 seçenek)
  3. Her fazın kuyruk seviyesi (her faz için 3 seviye: boş / az / çok)
  - Kuyruk seviyesi, o fazda yeşil alan şeritlerin ortalama kuyruk doluluğundan hesaplanıyor.
  - **Eşikler elle seçilmedi, veriden hesaplandı** (`src/calibrate_obs.py`): kural tabanlı yöntem eğitim tohumları 1–3'te, normal talepte koşturuldu, faz kuyruklarının dağılımına bakıldı. Değerlerin %72'si tam 0 (fazda duran araç yok) olduğu için yüzdelikler çakışıyor (25. ve 50. yüzdelik 0). Bu yüzden **boş** = tam 0; **az / çok** sınırı, kutuları en dengeli dolduran noktadan seçildi: 0,066 (fazda ortalama ~2,5 duran araç). Doluluk: boş %72, az %19, çok %9. Sonuç: `results/kalibrasyon/ql_kutu_esikleri.json`.
  - Toplam durum sayısı: 4 × 2 × 3⁴ = **648** (şartnamedeki 500–2000 aralığında). 4 seviye 2048 durum verip aralığın dışına çıkıyordu.
  - Kuyruk tek tek şerit yerine faz başına gruplandı. Tek tek şeritle 4⁸ = 65 536 durum olurdu ve tablo dolmazdı.
- **Eylem:** hangi yeşil faz yansın (4 seçenek; SUMO-RL eylemi). Faz değişirse araya 2 sn sarı girer. Minimum yeşil (5 sn) dolmadan verilen değişiklik isteğini SUMO-RL yok sayar.
- **Ödül (üç ayrı model eğitilir):**

| Ad | Ne ölçer | Kodda |
|---|---|---|
| `bekleme_farki` | Önceki adımın toplam birikmiş beklemesi − şimdiki. Bekleme azalırsa pozitif. | `src/rewards.py`, kendi kodumuz |
| `kuyruk` | −(giriş şeritlerinde duran araç sayısı). Kuyruk kısaldıkça artar. | `src/rewards.py` |
| `basinc` | −(giriş şeritlerindeki araç − çıkış şeritlerindeki araç). Kavşaktan araç akıttıkça artar. | `src/rewards.py` |

Ödül işaret testi (doğrulama testi 3) geçti: kural tabanlı her üç ödülde rastgele politikadan daha yüksek getiri alıyor. `bekleme_farki` bir fark ödülü olduğu için bölüm toplamı kendini götürüyor; karşılaştırma eyleme bağlı getiri kısmıyla yapıldı (`src/validate.py`).

## Ayarlar (hiperparametreler)
| Ad | Değer | Anlamı |
|---|---|---|
| α (`alpha`) | 0,1 | Her güncellemede ne kadar değişsin |
| γ (`gamma`) | 0,95 | Gelecekteki ödülün bugünkü değeri. Adım 5 sn olduğu için yaklaşık 1–2 dk ilerisi hesaba katılıyor. |
| ε | 1,0 → 0,05 | İlk %70 bölümde doğrusal azalır |
| kuyruk sınırları | 0 ve 0,066 (3 seviye) | Boş (tam 0) / az / çok; `results/kalibrasyon/ql_kutu_esikleri.json` |
| bölüm sayısı | 100 | Her bölüm 3600 sn. Eğitim tohumları 1–10 sırayla döner, yani her tohum 10 kez görülür. |
| checkpoint | 5 bölümde bir | `results/models/q_<ödül>_<tohum>.npz` |
| eğitim tohumu | 1, 2, 3, 4, 5 | Her ödül için 5 bağımsız eğitim (ajanın rastgeleliği farklı; 2026-12-13'e kadar 0, 1, 2) |
| en uzun yeşil | 60 sn | Ortak koşucu zorlar; aşağıdaki "Seçenek A" bölümü |
| değerlendirme | 10 bölümde bir | Açgözlü (ε = 0), eğitim tohumu 1'de; öğrenme eğrisi buradan |

## Neden seçildi?
- Pekiştirmeli öğrenmenin en temel ve en anlaşılır yöntemi. Tablo açıkça görülebiliyor, "neyi öğrendi" sorusuna cevap verilebiliyor.
- DQN ile karşılaştırınca "sinir ağı gerçekten gerekli mi?" sorusu cevaplanıyor.

## Tasarım kararları (onaylandı)
1. **Eylem tanımı:** İlk taslak "fazı koru / sonrakine geç" diyordu. SUMO-RL'nin kendi eylemi "4 fazdan birini seç" ve kod bu haliyle yazıldı.
   - Avantajı: sıra zorunluluğu yok, kalabalık faza doğrudan dönülebiliyor. DQN ve kural tabanlı da aynı eylemi kullanıyor, karşılaştırma adil.
   - Dezavantajı: 2 yerine 4 eylem, tablo daha büyük.
2. **Üçüncü ödül:** İlk taslakta "kuyruk uzunluğu" ve "toplam bekleyen araç" ayrı yazılmıştı, ama SUMO-RL'de ikisi aynı şeyi ölçüyor (duran araç sayısı). Bu yüzden üçüncü ödül olarak literatürde yaygın olan **basınç (pressure)** seçildi.
3. **100 bölüm** yeterli mi? Öğrenme eğrisi düzleşmezse artırılabilir (`--episodes`). Bu karar yalnızca eğitim eğrisine bakılarak verilmeli, test sonucuna bakılarak değil.

## Duman testi (2026-12-02, 2 bölüm, 6 model paralel)
- Bütün ödüllerle hatasız çalıştı. Bir bölüm 6 süreç paralelken ~26–32 sn sürdü.
- Checkpoint'ten devam (`--resume`) ve test modunda yükleme çalıştı. S3 sensör arızasında gözlem bozuluyor.
- 2 bölümde öğrenme beklenmez (ε hâlâ yüksek). Sayılar yalnızca kodun çalıştığını gösteriyor.

## Süre tahmini
3 ödül × 100 bölüm, DQN ile birlikte 6 model paralel. Bölüm başına ~30 sn olduğu için **yaklaşık 50–60 dk**.

## Bulgu: basınç ödülüyle Q-Learning kararsız (İLK KOŞU, eşit olmayan sınırlar, eğitim tohumu 0–2; arşiv `results/arsiv/ilk_kosu_esitsiz_sinirlar/`; yalnızca eğitim verisiyle incelendi)
Açgözlü değerlendirmeler (ε = 0, eğitim tohumu 1, 10 bölümde bir; `results/learning/q_basinc_<tohum>_deger.csv`):

| Eğitim tohumu | Bölüm 50'ye kadar | Kilitlenen değerlendirmeler (ort. toplam bekleme) | Son değerlendirme (bölüm 100) | Ziyaret oranı (ilk → son) |
|---|---|---|---|---|
| 0 | 6–13 sn, düzgün | bölüm 80: 1045 sn, 100: 915 sn (582 / 538 araç giremedi) | 914,6 sn, kilitli | 0,21 → 0,49 |
| 1 | 8–18 sn | bölüm 70: 225 sn | 10,8 sn | 0,21 → 0,49 |
| 2 | 12–14 sn | bölüm 60: 1255 sn, 90: 240 sn | 24,2 sn | 0,23 → 0,50 |

- Keşifli eğitim bölümlerinde (ε = 0,05) üç tohum da sağlıklı: son 10 bölümde ort. toplam bekleme ~10 sn, ödül ~−2500.
- Ödülün işareti doğru (kötü değerlendirmede ödül çok daha negatif; işaret testi 3 de geçmişti). Ölçeği normal: adım başı ~−3,4, kilitlenmede ~−75.
- **Kod hatası bulunmadı.** Neden: (1) SUMO-RL `max_green` değerini saklıyor ama uygulamıyor (`traffic_signal.py`, `set_next_phase`), yani ajan bir fazı sonsuza dek yeşil tutabilir. (2) 3 seviyeli durumda kuyruklar dolunca farklı durumlar aynı görünür. Açgözlü politika böyle bir durumda "fazı koru" eylemine kilitlenirse diğer kollar aç kalır. Eğitimde %5 rastgele eylem bu döngüyü kırdığı için eğitim ölçüleri iyi görünür.
- Basınç ödülü (giriş − çıkış araç) ağa giremeyen araçları görmez; şerit dolunca ceza artmaz. Bu yüzden kilitlenme kuyruk ve bekleme farkı ödüllerine göre daha az cezalanır. Kuyruk ödülünde de bir kez (tohum 2, bölüm 80) kilitlenme görüldü; bekleme farkında hiç görülmedi.
- Üç tohum da etkileniyor, yalnızca biri değil. Yeniden eğitim yapılmadı (kod hatası yok). Karar: RL için de en uzun yeşil sınırı uygulandı (aşağıdaki "Seçenek A"); model seçimi değişmedi (son bölüm).

## Seçenek A: ortak yeşil sınırları (2026-12-13, öğrenci kararı)
- Bütün yöntemlerde en kısa yeşil 5 sn, en uzun yeşil 60 sn (`config.MIN_GREEN`, `config.MAX_GREEN`).
- SUMO-RL en uzun yeşili uygulamadığı için sınır ortak koşucuda zorlanır (`runner.run_episode`, eğitimde ve testte aynı kod):
  ajan mevcut yeşil fazı seçtiyse ve bu adımla (5 sn) yeşil 60 sn'yi aşacaksa, eylem faz sırasındaki **bir sonraki yeşil faza**
  çevrilir: (faz + 1) mod 4. Yani Kuzey/Güney düz → Kuzey/Güney sola → Doğu/Batı düz → Doğu/Batı sola → başa.
  Arada SUMO-RL'nin normal 2 sn sarısı yanar. Q-tablosu / DQN, ajanın istediği değil **gerçekten uygulanan** eylemden öğrenir.
- Yeşil süresi her simülasyon saniyesinde ışığın durum metninden ölçülür (`RedTimer`): yeşil içeren durum metni değişmeden
  kaç saniye sürdü. Her koşuda `max_yesil_sn` ve `zorunlu_faz_degisimi` sütunları yazılır.
- Kural tabanlı en kısa yeşil 10 → 5 sn. Sabit, Webster ve GA etkilenmez (yeşilleri zaten 5–60 sn içinde).
- Eğitim: 5 bağımsız eğitim tohumu (1–5; ajanın kendi rastgeleliği). Trafik tohumları yine 1–10.
- Önceki koşu: `results/arsiv/ilk_kosu_esitsiz_sinirlar/`.

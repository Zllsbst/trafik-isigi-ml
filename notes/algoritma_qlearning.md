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
- ε eğitimin başında 1 (hep rastgele). İlk %80 bölümde doğrusal olarak 0,05'e iner ve orada kalır.
- **Testte ε = 0** ve öğrenme kapalı.

## Durum / eylem / ödül
- **Durum:** üç parçadan oluşuyor:
  1. Şu an hangi faz yeşil (4 seçenek)
  2. Minimum yeşil süresi doldu mu (2 seçenek)
  3. Her fazın kuyruk seviyesi (her faz için 4 seviye)
  - Kuyruk seviyesi, o fazda yeşil alan şeritlerin ortalama kuyruk doluluğundan hesaplanıyor: **boş** < 0,02 ≤ **az** < 0,15 ≤ **orta** < 0,40 ≤ **çok**.
  - Toplam durum sayısı: 4 × 2 × 4⁴ = **2048** (`CLAUDE.md`'deki 500–2000 hedefine uygun).
  - Kuyruk tek tek şerit yerine faz başına gruplandı. Tek tek şeritle 4⁸ = 65 536 durum olurdu ve tablo dolmazdı.
- **Eylem:** hangi yeşil faz yansın (4 seçenek; SUMO-RL eylemi). Faz değişirse araya 2 sn sarı girer. Minimum yeşil (5 sn) dolmadan verilen değişiklik isteğini SUMO-RL yok sayar.
- **Ödül (üç ayrı model eğitilir):**

| Ad | Ne ölçer | Kodda |
|---|---|---|
| `diff-waiting-time` | Bekleme süresindeki azalma: önceki adımın toplam beklemesi − şimdiki (÷100). Bekleme azalırsa pozitif. | SUMO-RL hazır |
| `queue` | −(kavşakta duran araç sayısı). Kuyruk kısaldıkça artar. | SUMO-RL hazır |
| `pressure` | Çıkış şeritlerindeki araç − giriş şeritlerindeki araç. Kavşaktan araç akıttıkça artar. | SUMO-RL hazır |

## Ayarlar (hiperparametreler)
| Ad | Değer | Anlamı |
|---|---|---|
| α (`alpha`) | 0,1 | Her güncellemede ne kadar değişsin |
| γ (`gamma`) | 0,95 | Gelecekteki ödülün bugünkü değeri. Adım 5 sn olduğu için yaklaşık 1–2 dk ilerisi hesaba katılıyor. |
| ε | 1,0 → 0,05 | İlk %80 bölümde doğrusal azalır |
| kuyruk sınırları | 0,02 / 0,15 / 0,40 | Boş / az / orta / çok |
| bölüm sayısı | 100 | Her bölüm 3600 sn. Eğitim tohumları 1–10 sırayla döner, yani her tohum 10 kez görülür. |
| checkpoint | 5 bölümde bir | `results/models/qlearning_<ödül>.npz` |

## Neden seçildi?
- Pekiştirmeli öğrenmenin en temel ve en anlaşılır yöntemi. Tablo açıkça görülebiliyor, "neyi öğrendi" sorusuna cevap verilebiliyor.
- DQN ile karşılaştırınca "sinir ağı gerçekten gerekli mi?" sorusu cevaplanıyor.

## Onay için karar noktaları
1. **Eylem tanımı:** `CLAUDE.md` "fazı koru / sonrakine geç" diyordu. SUMO-RL'nin kendi eylemi "4 fazdan birini seç" ve kod bu haliyle yazıldı.
   - Avantajı: sıra zorunluluğu yok, kalabalık faza doğrudan dönülebiliyor. DQN ve kural tabanlı da aynı eylemi kullanıyor, karşılaştırma adil.
   - Dezavantajı: 2 yerine 4 eylem, tablo daha büyük.
2. **Üçüncü ödül:** `CLAUDE.md`'de "kuyruk uzunluğu" ve "toplam bekleyen araç" ayrı yazılmıştı, ama SUMO-RL'de ikisi aynı şeyi ölçüyor (duran araç sayısı). Bu yüzden üçüncü ödül olarak literatürde yaygın olan **basınç (pressure)** seçildi.
3. **100 bölüm** yeterli mi? Öğrenme eğrisi düzleşmezse artırılabilir (`--episodes`). Bu karar yalnızca eğitim eğrisine bakılarak verilmeli, test sonucuna bakılarak değil.

## Duman testi (2026-12-02, 2 bölüm, 6 model paralel)
- Bütün ödüllerle hatasız çalıştı. Bir bölüm 6 süreç paralelken ~26–32 sn sürdü.
- Checkpoint'ten devam (`--resume`) ve test modunda yükleme çalıştı. S3 sensör arızasında gözlem bozuluyor.
- 2 bölümde öğrenme beklenmez (ε hâlâ yüksek). Sayılar yalnızca kodun çalıştığını gösteriyor.

## Süre tahmini
3 ödül × 100 bölüm, DQN ile birlikte 6 model paralel. Bölüm başına ~30 sn olduğu için **yaklaşık 50–60 dk**.

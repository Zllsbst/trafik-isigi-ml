# DQN (Deep Q-Network)

**Kod:**
- `src/agents/dqn.py`:
  - `QNetwork`: sinir ağı.
  - `DQNAgent`: `act()` eylem seçer, `learn()` tekrar belleğine ekler ve ağı günceller, `save()` / `load()` kaydeder ve yükler.
- PyTorch ile sıfırdan yazıldı, hazır RL kütüphanesi kullanılmadı.
- Eğitim ve test Q-Learning ile aynı scriptlerde: `src/train_rl.py`, `src/test_all.py`.

## Nasıl çalışıyor?
Q-Learning ile aynı fikir: "Bu durumda hangi faz ileride en az beklemeyi getirir?"

Fark şu: Q değerleri bir tabloda tutulmuyor, **küçük bir sinir ağı** tahmin ediyor.
- Ağa gözlemin tamamı (21 sayı) veriliyor.
- Ağ 4 eylemin her biri için bir Q değeri çıkarıyor.
- Böylece gözlemi kaba gruplara ayırmak gerekmiyor (Q-Learning'de kuyruğu 3 seviyeye ayırmıştık: eşikler 0 ve 0,066). Ağ, benzer durumlardan genelleme yapabiliyor.

**Öğrenme:** Hedef yine aynı: `ödül + γ × sonraki durumdaki en iyi Q`. Ağ, kendi tahminini bu hedefe yaklaştıracak şekilde güncelleniyor. Fark, Huber kaybı ve Adam ile ölçülüyor.

**Kararlı öğrenme için iki hile:**
1. **Tekrar belleği (replay buffer):** Son 50 000 adım bir bellekte saklanıyor. Her adımda bellekten rastgele 64 adım seçilip onlarla öğreniliyor.
   - Neden? Art arda gelen adımlar birbirine çok benziyor. Sırayla öğrenilirse ağ son birkaç dakikayı ezberler.
2. **Hedef ağ:** Hedef değer, ağın ayrı bir kopyasıyla hesaplanıyor. Bu kopya 500 adımda bir güncelleniyor.
   - Neden? Ağ hem tahmin edip hem de hedefi kendisi belirlerse, sürekli kaçan bir hedefi kovalar.

**Keşif:** ε **adım başına**, toplam eğitim adımlarının ilk %50'sinde 1,0'dan 0,05'e iniyor (şartname bölüm 5). Testte ε = 0.

## Durum / eylem / ödül
- **Durum:** SUMO-RL gözleminin tamamı, 21 sayı (0–1 arası):
  - 4: faz (hangisi yeşil)
  - 1: minimum yeşil doldu mu
  - 8: şerit yoğunluğu
  - 8: şerit kuyruğu
- **Eylem:** hangi yeşil faz yansın (4 seçenek). Q-Learning ve kural tabanlı ile aynı.
- **Ödül:** Q-Learning ile aynı üç tanım, her biri için ayrı model: `bekleme_farki`, `kuyruk`, `basinc` (`src/rewards.py`). Ayrıntı `algoritma_qlearning.md` dosyasında.

## Ayarlar (hiperparametreler)
| Ad | Değer | Anlamı |
|---|---|---|
| ağ | 21 → 64 → 64 → 4, ReLU | İki gizli katman |
| γ | 0,95 | Q-Learning ile aynı |
| öğrenme oranı | 0,001 (Adam) | |
| tekrar belleği | 50 000 adım | Yaklaşık 70 bölüm (bölüm başına 720 adım) |
| batch | 64 | Her güncellemede kullanılan adım sayısı |
| öğrenme başlangıcı | 1000 adım | Bellek biraz dolmadan öğrenme başlamaz |
| hedef ağ güncellemesi | 500 adımda bir | |
| gradyan kırpma | 10 | Ani büyük güncellemeleri önler |
| ε | 1,0 → 0,05 | Toplam adımların ilk %50'sinde |
| ödül ölçeği | bekleme_farki 17,5; kuyruk 2,7; basinc 4,1 | Ödül bu sayıya bölünür. Kural tabanlı koşudan (eğitim tohumu 1–3) adım başı ortalama mutlak ödül; `results/kalibrasyon/dqn_odul_olcegi.json` |
| eğitim tohumu | 1, 2, 3, 4, 5 | Her ödül için 5 bağımsız eğitim (2026-12-13'e kadar 0, 1, 2). Yoğun talep ek deneyi: 1, 2, 3 |
| en uzun yeşil | 60 sn | SUMO-RL uygulamıyor; ortak koşucu zorlar (fazı koru → sıradaki yeşil faz), eğitimde ve testte. Ayrıntı `notes/algoritma_qlearning.md` "Seçenek A" |
| bölüm sayısı | 100 | Q-Learning ile aynı |
| checkpoint | 5 bölümde bir | Bellek dahil, `results/models/dqn_<ödül>_<tohum>.pt` |

Bu değerler DQN uygulamalarında yaygın başlangıç değerleri, ayar yapılmadı.

## Neden seçildi?
- Pekiştirmeli öğrenmeyle trafik ışığı kontrolünde en çok kullanılan yöntem (Wei vd. derlemesi, RESCO karşılaştırması).
- Q-Learning ile kıyaslandığında "gözlemi gruplamadan, ağla öğrenmek fark yaratıyor mu?" sorusu cevaplanıyor.

## Kontroller (2026-12-02)
- PyTorch 2.15 (CPU) çalışıyor. Paralel koşularda süreçler birbirinin çekirdeğini kapmasın diye her süreç 1 iş parçacığı (thread) kullanıyor.
- **Duman testi (2 bölüm × 3 ödül):** Hatasız çalıştı, bölüm başına ~30–37 sn sürdü. Checkpoint'ten devam (`--resume`) ve test modunda yükleme çalıştı.
- 2 bölümde öğrenme beklenmez. Sayılar yalnızca kodun çalıştığını gösteriyor.

## Tasarım kararları (onaylandı)
Q-Learning ile aynı: eylem tanımı, üçüncü ödülün basınç olması, 100 bölüm.

DQN için ek olarak: Ödüllerin büyüklükleri çok farklı.
- `diff-waiting-time`: bölüm başına toplam ~ −20
- `queue` ve `pressure`: ~ −25 000

Bu yüzden ödül ölçekleme eklendi (şartname bölüm 5): her ödül, eğitim tohumlarında ölçülen adım başı ortalama mutlak değerine bölünüyor.

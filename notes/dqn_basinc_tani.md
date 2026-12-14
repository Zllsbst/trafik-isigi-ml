# DQN (basınç) S1 çöküş tanısı (ek analiz, sonuçlar görüldükten sonra, 2026-12-14)
Veri: `paper/tables/tablo_dqn_basinc_tani.csv` (eğitim tohumu 1–5, S1 ve aynı modellerin S0'ı, test tohumu 101–110; izleme koşuları `src/tani_izleme.py`, summary_all ile birebir aynı sonuç). Yeni eğitim yok.
- S0'da beş model ayırt edilemiyor: bekleme 3,2–3,6 sn, yeşil payları ve ortalama yeşil süreleri neredeyse aynı (K-G düz ~14 sn). Çöküş normal trafikteki davranıştan önceden görülmüyor.
- Şok sırasında (1200–1500 sn) çöken modeller (2, 4) K-G düz fazını uzun tutuyor: ortalama yeşil 34,6 / 44,3 sn (sağlamlar 12,6–25,3), K-G düz yeşil payı %79–81; şok içi zirve kuyruk 34 / 39 araç (sağlamlar 12–23).
- Şok sonrasında (1500–3600 sn) çöken modellerde yeşil zamanının %85–87'si K-G düz, D-B düz %1–2, D-B sol ~%0. K-G düz yeşili ortalama ~52 sn; en uzun yeşil sınırı (60 sn) ~27 kez tetikleniyor (sağlamlarda 0–0,2).
- Gözlem: sınır fazı +1 kuralıyla K-G sol'a (faz 1) çeviriyor; politika hemen K-G düz'e dönüyor (en sık seçim: 0→0, 1→0). Yani sınır D-B kollarına yeşil sağlamıyor.
- Sonuç: D-B kollarında ortalama toplam bekleme 467–782 sn (sağlamlarda 7–16), D-B en uzun kırmızı 883 / 2115 sn; şok sonrası ortalama duran araç 48 / 52 (sağlamlarda ~1); giremeyen araç 26 / 69. K-G kolları 9–15 sn ile etkilenmemiş görünüyor.
- Sağlam model 3 de şokta K-G düz'ü uzatıyor (25 sn) ama şok bitince S0 davranışına dönüyor (şok sonrası paylar S0 ile aynı).
- Olası açıklama (KANITLANMADI): şokta K-G kuyrukları eğitimde görülmeyen düzeylere çıkınca ağın çıktısı K-G düz'e kilitleniyor ve D-B'nin büyüyen kuyruğu bu tercihi bozmaya yetmiyor; hangi gözlem girdisinin buna yol açtığı ölçülmedi (ağın iç değerlerine bakılmadı).
- Olası açıklama (KANITLANMADI): basınç ödülü giren ve çıkan araç farkına dayandığı için yoğun K-G akışında K-G yeşili yüksek ödül verir; bu, eğitim tohumuna bağlı olarak öğrenilmiş olabilir.
- Yöntem notu: en uzun yeşil kuralının "sonraki faz" seçimi bu kavşakta aynı yönün sol fazına gidiyor; bu, sınırın adalet korumasını zayıflatan gözlenmiş bir tasarım özelliği.

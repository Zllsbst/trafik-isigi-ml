# Talep seviyeleri (şartname bölüm 7)

**Yöntem:** SUMO'nun `--scale` seçeneği kullanıldı. `sumo --help` açıklaması: "Scale demand by the given factor (by discarding or duplicating vehicles)". Rota dosyasına dokunulmadı.
- Taban talep: SUMO-RL'nin hazır `single-intersection-vhvh.rou.xml` dosyası, ilk 3600 sn'si.
- Bu talep gerçek veriye dayanmıyor. Makalede **varsayım** olarak etiketlenecek.

**Kalibrasyon:** Sabit zamanlı program (net.xml, 33/6/33/6 sn), yalnızca eğitim tohumları 1–3, 3600 sn. Kod: `src/calibrate_demand.py`. Çıktı: `results/kalibrasyon/talep_olcekleri.csv` (2026-12-13).

| Ölçek | Geçen | Giremeyen | Girişte bekleme (sn) | Bekleme, bitirenler (sn) | Toplam bekleme (sn) | Ort. duran | En çok duran |
|---|---|---|---|---|---|---|---|
| 0.30 | 744 | 0 | 0.7 | 21.3 | 22.0 | 4.5 | 12.3 |
| 0.35 | 867 | 0 | 0.8 | 25.4 | 26.2 | 6.2 | 16.0 |
| **0.40** | 964 | **0** | **0.7** | 54.0 | 58.5 | 16.1 | 39.7 |
| 0.45 | 1061 | 19 | 16.2 | 80.2 | 99.4 | 26.1 | 49.3 |
| 0.50 | 1160 | 44 | 39.2 | 82.7 | 123.0 | 29.2 | 53.3 |
| 0.70 | 1528 | 171 | 151.0 | 77.7 | 224.3 | 35.7 | 56.3 |
| 0.85 | 1817 | 255 | 192.7 | 70.1 | 256.7 | 37.9 | 58.0 |
| 1.00 | 2091 | 348 | 228.9 | 66.9 | 288.9 | 41.7 | 66.0 |

(Ara ölçekler 0.6, 0.75, 0.8 ve 0.9 CSV dosyasında.)

## Neden bu kadar düşük bir ölçekte kilitleniyor?
Darboğaz Kuzey ve Güney'den **sola dönüşler** (`flow_ne`, `flow_sw`). Sabit programda bu fazın yeşili her 86 sn'lik çevrimde yalnızca **6 sn**.

Tohum 1'de akım bazında bakıldı:
- **Ölçek 0.5'te:** girişte bekleyen araçların hepsi bu iki sola dönüş akımından (20 ve 21 araç). Diğer bütün akımlarda girişte bekleme ~0–1,5 sn.
- **Ölçek 1.0'da:** sola dönen araçlardan 170 ve 176'sı ağa hiç giremiyor.

"Bitirenlerin beklemesi" talep azaldıkça artıyor gibi görünüyor (66.9 → 82.7 sn). Bu bir **hayatta kalan yanlılığı**: düşük talepte sola dönen araçlar ağa girebiliyor ve uzun beklemeleri ortalamaya giriyor, yüksek talepte ise hiç giremedikleri için sayılmıyorlar. Ana ölçüt olarak toplam beklemenin (girişte bekleme dahil) seçilmesinin nedeni tam olarak bu.

## Seçilen seviyeler (bütün koşularda kullanılan değerler)
| Seviye | Ölçek | Gerekçe |
|---|---|---|
| Az | 0.30 | Kavşak rahat: toplam bekleme ~22 sn, en çok ~12 duran araç |
| **Normal (ana karşılaştırma, eğitim)** | **0.40** | Kuyruklar oluşuyor (en çok ~40 duran araç) ama girişte birikme yok (giremeyen 0, girişte bekleme ~0,7 sn). 0.45'te birikme başlıyor. |
| Yoğun | 1.00 | Orijinal vhvh talebi, kilitlenmeye yakın |

Normal seviyede saatlik talep: Kuzey ve Güney 400'er araç (düz 140, sağ 140, sol 120), Doğu ve Batı 100'er araç. Toplam yaklaşık 1000 araç/sa.

**Şoklar normal seviyenin üzerine eklenir:**
- **S1:** 1200–1500 sn arasında bütün kollarda talep ×2. Bu, ölçek 0.80'e denk gelir.
- **S2:** aynı aralıkta Doğu kolunda talep ×3 (100 → 300 araç/sa).

# Webster sabit programı (ikinci baz yöntem)

## Ne yapıyor?
Trafik mühendisliğinin klasik formülüyle (Webster, 1958) talebe göre ayarlanmış bir **sabit** program çıkarıyor. Öğrenme yok. "Mühendisin elle hesaplayacağı iyi bir sabit program" baz yöntemi. Asıl soru şu: öğrenen yöntemler bunu geçebiliyor mu?

## Adımlar (`src/webster.py`)
1. **Doygun akışı ölç (s):** Kuyruk dolu bir şeritten yeşilde saniyede kaç araç geçiyor? Sabit programla, yoğun talepte, yalnızca eğitim tohumları 1–2'de ölçüldü.
   - Yalnızca yeşil başında en az 6 duran aracı olan yeşiller sayıldı.
   - Yeşilin ilk 3 saniyesi (kalkış kaybı) atlandı.
   - Sonuç: düz/sağ şeridi saatte ~1763 araç, sola dönüş şeridi saatte ~1115 araç.
   - Doğu ve Batı şeritleri hiç dolmadığı için, aynı tip Kuzey/Güney şeridinin değerini aldılar. Bütün giriş şeritlerinin geometrisi aynı (net.xml'den kontrol edildi).
2. **Talep (q):** Rota dosyasındaki akımlar × normal talep ölçeği 0,40. Test tohumu kullanılmadı.
3. **Faz başına yük oranı:** Her faz için y = o fazın en yüklü şeridinin q / s oranı. Sonuçlar 0,159 / 0,108 / 0,045 / 0,018; toplam Y = 0,33.
4. **Çevrim:** C0 = (1,5·L + 5) / (1 − Y). L = toplam kayıp süre, ölçülen değer ~1,5 sn. Formül 10,7 sn veriyor.
   - Bu çevrim kurulamaz: her fazın en az 5 sn yeşili ve 2 sn sarısı var, yani çevrim en az 28 sn.
   - Bu yüzden çevrim kurulabilir en kısa değere, **asgari çevrim 28 sn**'ye (4 × (5 sn yeşil + 2 sn sarı)) çekildi. Webster'ın kendisi de "çok kısa çevrim pratikte kullanılmaz" der.
5. **Yeşil süreler:** Etkin yeşil, y oranlarına göre paylaştırıldı, sonra 5–60 sn aralığına kırpıldı.
   - **Sonuç: [12, 6, 5, 5] sn** yeşil. Etkin yeşillerin bir kısmı 5 sn alt sınıra yükseltildiği için sarılarla birlikte **tam çevrim 36 sn** (yeşiller 28 + sarılar 8). Mevcut program [33, 6, 33, 6], çevrim 86 sn.
   - Yoğun talep (ölçek 1,00, `results/models/webster_yogun.json`): Y = 0,824 < 1, formül uygulanabilir; C0 = 40,9 sn, yeşiller [18, 11, 5, 5], sarılarla çevrim 47 sn (bkz. `notes/yogun_egitim.md`).

Çıktı dosyası: `results/models/webster_normal.json`. Hesaplamanın bütün ara değerleri bu dosyada.

## Dikkat
- Ölçülen kayıp süre beklenenden küçük (faz başına ~1 sn). SUMO'da sarıda da araç geçiyor, bu kaybı telafi ediyor. Webster formülünü kısa çevrime iten şey bu; makalede açıkça yazılmalı.
- Eğitim tohumlarında (1–3) ilk kontrol, toplam beklemenin ortalaması:

  | Yöntem | Toplam bekleme (sn) |
  |---|---|
  | Sabit | 58,5 |
  | Kural tabanlı | 10,7 |
  | Webster | 9,7 |

  Bu bir test sonucu değil, yalnızca programın makul olduğunu gösteriyor.
- GA başlangıç popülasyonuna bu program konuyor (şartname bölüm 3).

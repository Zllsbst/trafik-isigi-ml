# Sensör k=8 davranışı (ek analiz, sonuçlar görüldükten sonra, 2026-12-14)
Veri: `paper/tables/tablo_sensor_k8_davranis.csv` (DQN 3 ödül × 5 tohum + kural; S3 k=8 ve S0, pencere 1200–1500 sn, test tohumu 101–110).
- k=8'de bütün şerit yoğunluk/kuyruk değerleri 0 görünür; politika yalnızca faz bilgisini ve "en kısa yeşil doldu mu" bitini görür. Kararlar o anki faza bağlı sabit bir kurala dönüşür (her modelde 10 test tohumunun 7–10.unda aynı eşleme).
- Kural tabanlı: bütün kuyruklar eşit (0) olduğu için mevcut fazı korur; 60 sn sınırı her seferinde sonraki faza geçirir → 4 fazlı, ~58 sn yeşilli sabit bir çevrim (300 sn'de 5 faz değişimi, 5 zorunlu).
- DQN'in çoğu modeli de "fazı koru"ya dönüşür (ör. basınç 1, 3, 5): yeşiller ~55–58 sn, 300 sn'de ~4 zorunlu değişim; S0'da aynı pencerede ortalama yeşil 8–15 sn ve zorunlu değişim 0.
- Bazı modeller iki faz arasında gidip gelir (kuyruk 2: 0↔1, bekleme farkı 3–4): 300 sn'de 30 değişim, 8 sn yeşil; diğer fazlar bu sürede hiç yeşil almaz (ör. kuyruk 2'de D-B %0).
- Pencere içi ortalama duran araç: k=8'de 14–17 (DQN, kural), S0'da 0,9–1,8, Webster S0'da 2,4. Pencere dışında (≤1200 ve >1800 sn) k=8 ile S0 aynı.
- Yani pencere içinde politika Webster'dan çok daha kötü; tüm koşu ortalamasının (DQN ödül ortalaması 8,7–10,1 sn) Webster'a (9,7 sn) yakın çıkması, 300 sn'lik bozulmanın 3600 sn'lik ortalamaya yayılmasından geliyor.
- Bu yakınlık bir tesadüf olarak okunmalı: politika Webster'a benzer bir program üretmiyor (Webster 12/6/5/5 sn yeşil, 36 sn çevrim; k=8'de ~58 sn yeşil ya da 2 faz arası salınım).
- Olası açıklama (KANITLANMADI): şok süresi uzasaydı k=8 sonucu Webster'dan belirgin biçimde kötüleşirdi; bu, yalnızca pencere içi duran araç sayısından çıkarılan bir beklenti, ayrı koşu yapılmadı.

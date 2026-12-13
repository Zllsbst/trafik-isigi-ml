# Arşiv: ilk koşu (2026-12-13, eşit olmayan yeşil sınırları)
Bu klasör, ilk tam koşunun bütün çıktılarıdır (GA, 18 RL modeli, 1230 test koşusu, summary_all.csv 1320 satır).
Neden arşivlendi: yöntemler farklı yeşil sınırlarıyla yarıştı (kural tabanlı en kısa yeşil 10 sn, diğerleri 5 sn;
Q-Learning/DQN için en uzun yeşil sınırı yoktu, SUMO-RL max_green'i uygulamıyor). Öğrenci kararıyla (Seçenek A)
bütün yöntemlerde en kısa yeşil 5 sn, en uzun yeşil 60 sn yapılıp deneyler yeniden koşuldu.
Makalede yeni koşunun sonuçları kullanılır; bu klasör yalnızca kayıttır.
Modeller (*.npz, *.pt) git'e girmez, yalnızca yerel diskte bu klasörde durur.
Yeni koşuya geri kopyalananlar (girdi, değişmedi): models/webster_normal.json, kalibrasyon/talep_olcekleri.csv.

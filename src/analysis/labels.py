"""Grafik ve tablo etiketleri tek yerde. Makale dili değişirse yalnızca LANG değişir."""
LANG = "tr"  # "tr" ya da "en"

_L = {
    "tr": {
        # yöntemler
        "sabit_zamanli": "Sabit zamanlı", "kural_tabanli": "Kural tabanlı",
        "genetik_algoritma": "Genetik algoritma", "q_learning": "Q-Learning", "dqn": "DQN",
        # ödüller
        "bekleme_farki": "bekleme farkı", "kuyruk": "kuyruk", "basinc": "basınç", "-": "",
        "webster": "Webster", "rastgele": "Rastgele",
        "webster_yogun": "Webster (yoğunda hesaplandı)", "genetik_algoritma_yogun": "Genetik algoritma (yoğunda eğitildi)",
        "dqn_yogun": "DQN (yoğunda eğitildi)",
        # senaryolar
        "S0_normal": "S0 Normal", "S1_yogunluk": "S1 Yoğunluk ×2", "S2_tek_kol": "S2 Tek kol ×3",
        "S0_az": "S0 Az talep", "S0_yogun": "S0 Yoğun talep",
        **{f"S3_k{k}": f"S3 Sensör arızası ({k} şerit)" for k in (1, 2, 3, 4, 6, 8)},
        "S3_kol": "S3 Kol karartması", "k_bozuk": "Bozuk şerit sayısı (k)",
        "az": "Az (0,30)", "normal": "Normal (0,40)", "yogun": "Yoğun (1,00)",
        # ölçütler
        "ort_toplam_bekleme_sn": "Ort. toplam bekleme (sn)", "ort_bekleme_sn": "Ort. bekleme, bitirenler (sn)",
        "ort_zaman_kaybi_sn": "Ort. zaman kaybı (sn)", "gecen_arac": "Geçen araç",
        "giremeyen_arac": "Giremeyen araç", "ort_duran_arac": "Ort. duran araç",
        "max_duran_arac": "En çok duran araç", "toplam_co2_mg": "Toplam CO$_2$ (kg)",
        "toplam_yakit_mg": "Toplam yakıt (kg)", "kol_bekleme_farki_sn": "Kollar arası bekleme farkı (sn)",
        "max_kirmizi_sn": "En uzun kırmızı (sn)", "max_toplam_bekleme_sn": "En uzun toplam bekleme (sn)",
        "zirve_kuyruk_sok": "Şokta zirve kuyruk (araç)", "bozulma_yuzde": "Bozulma (%)",
        "toparlanma_sn": "Toparlanma süresi (sn)", "sok_alan_arac_sn": "Şok alanı (araç·sn)",
        # eksenler ve diğer
        "zaman_sn": "Simülasyon zamanı (sn)", "duran_arac": "Duran araç sayısı", "bolum": "Bölüm",
        "nesil": "Nesil", "uygunluk": "Uygunluk: ort. toplam bekleme (sn)", "en_iyi": "En iyi",
        "ortalama": "Ortalama", "sok_araligi": "Şok aralığı", "kol": "Giriş kolu",
        "yontem": "Yöntem", "degisim": "Baz yönteme göre değişim (%)", "p": "p (Wilcoxon)",
        "egitim_suresi_dk": "Eğitim süresi (dk)", "toparlanmadi": "toparlanmadı",
        "n_t": "Kuzey", "s_t": "Güney", "e_t": "Doğu", "w_t": "Batı",
    },
    "en": {
        "sabit_zamanli": "Fixed-time", "kural_tabanli": "Rule-based",
        "genetik_algoritma": "Genetic algorithm", "q_learning": "Q-Learning", "dqn": "DQN",
        "bekleme_farki": "wait diff.", "kuyruk": "queue", "basinc": "pressure", "-": "",
        "webster": "Webster", "rastgele": "Random",
        "webster_yogun": "Webster (computed for high demand)", "genetik_algoritma_yogun": "Genetic algorithm (trained on high demand)",
        "dqn_yogun": "DQN (trained on high demand)",
        "S0_normal": "S0 Normal", "S1_yogunluk": "S1 Surge ×2", "S2_tek_kol": "S2 One arm ×3",
        "S0_az": "S0 Low demand", "S0_yogun": "S0 High demand",
        **{f"S3_k{k}": f"S3 Sensor fault ({k} lanes)" for k in (1, 2, 3, 4, 6, 8)},
        "S3_kol": "S3 Approach blackout", "k_bozuk": "Faulty lanes (k)",
        "az": "Low (0.30)", "normal": "Normal (0.40)", "yogun": "High (1.00)",
        "ort_toplam_bekleme_sn": "Mean total delay (s)", "ort_bekleme_sn": "Mean waiting, finished (s)",
        "ort_zaman_kaybi_sn": "Mean time loss (s)", "gecen_arac": "Throughput (veh)",
        "giremeyen_arac": "Vehicles not inserted", "ort_duran_arac": "Mean halted vehicles",
        "max_duran_arac": "Max halted vehicles", "toplam_co2_mg": "Total CO$_2$ (kg)",
        "toplam_yakit_mg": "Total fuel (kg)", "kol_bekleme_farki_sn": "Arm delay gap (s)",
        "max_kirmizi_sn": "Longest red (s)", "max_toplam_bekleme_sn": "Max total delay (s)",
        "zirve_kuyruk_sok": "Peak queue in shock (veh)", "bozulma_yuzde": "Degradation (%)",
        "toparlanma_sn": "Recovery time (s)", "sok_alan_arac_sn": "Shock area (veh·s)",
        "zaman_sn": "Simulation time (s)", "duran_arac": "Halted vehicles", "bolum": "Episode",
        "nesil": "Generation", "uygunluk": "Fitness: mean total delay (s)", "en_iyi": "Best",
        "ortalama": "Mean", "sok_araligi": "Shock window", "kol": "Approach",
        "yontem": "Method", "degisim": "Change vs. baseline (%)", "p": "p (Wilcoxon)",
        "egitim_suresi_dk": "Training time (min)", "toparlanmadi": "not recovered",
        "n_t": "North", "s_t": "South", "e_t": "East", "w_t": "West",
    },
}


def L(key: str) -> str:
    return _L[LANG].get(key, key)


def method_label(yontem: str, odul: str = "-") -> str:
    """'q_learning', 'queue' -> 'Q-Learning (kuyruk)'"""
    return L(yontem) + (f" ({L(odul)})" if odul and odul != "-" else "")

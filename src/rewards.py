"""Q-Learning ve DQN için üç ödül tanımı (şartname bölüm 6), kendi kodumuzda.

Hepsi SUMO-RL'ye `reward_fn` olarak verilir; SUMO-RL her karar adımında (5 sn) `fn(ts)` çağırır.
`ts` = SUMO-RL TrafficSignal nesnesi: ts.lanes (giriş şeritleri), ts.out_lanes (çıkış şeritleri),
ts.sumo (TraCI bağlantısı).
İşaret kuralı: trafik kötüleştikçe ödül AZALIR (tests: src/validate.py, test 3).
"""


def bekleme_farki(ts) -> float:
    """Önceki adımın toplam beklemesi − şimdiki toplam bekleme (giriş şeritlerindeki araçlar, sn).

    Bekleme azalınca pozitif, artınca negatif. Toplam bekleme SUMO-RL'nin şerit başına birikmiş
    bekleme hesabıyla okunur (araç şerit değiştirince çift sayılmaz). SUMO-RL'nin
    'diff-waiting-time' ödülüyle aynı fikir, ama /100 bölmesi yok (ölçek DQN'de ayrıca yapılır).
    """
    now = sum(ts.get_accumulated_waiting_time_per_lane())
    prev = getattr(ts, "_onceki_bekleme", 0.0)
    ts._onceki_bekleme = now
    return prev - now


def kuyruk(ts) -> float:
    """−(giriş şeritlerinde duran araç sayısı). Hızı 0,1 m/sn altındaki araç 'duran' sayılır (SUMO)."""
    return -float(sum(ts.sumo.lane.getLastStepHaltingNumber(l) for l in ts.lanes))


def basinc(ts) -> float:
    """−(giriş şeritlerindeki araç − çıkış şeritlerindeki araç).

    Girişte araç birikince basınç artar, ödül azalır (MaxPressure / PressLight geleneği).
    """
    giris = sum(ts.sumo.lane.getLastStepVehicleNumber(l) for l in ts.lanes)
    cikis = sum(ts.sumo.lane.getLastStepVehicleNumber(l) for l in ts.out_lanes)
    return -float(giris - cikis)


REWARD_FUNCS = {"bekleme_farki": bekleme_farki, "kuyruk": kuyruk, "basinc": basinc}

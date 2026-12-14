"""Ek analiz 1 (sonuçlar görüldükten sonra, 2026-12-14): yoğunda eğitilmiş yöntemlerin istatistiği.

Yalnızca results/summary_all.csv okunur; simülasyon yok. Senaryo S0_yogun, test tohumları 101–110.
DQN (yoğunda eğitildi): her test tohumunda 3 eğitim tohumunun ortalaması alınır (birim = test tohumu).
Eşleştirilmiş tam Wilcoxon + Holm (8 çift tek aile).
Çıktı: paper/tables/tablo_yogun_testleri.csv, paper/tables/tablo_yogun_tohum.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from analysis.stats import holm, wilcoxon_exact  # noqa: E402

TAB = config.TABLES_DIR
M = "ort_toplam_bekleme_sn"
SEEDS = config.TEST_SEEDS
ODUL_AD = {"basinc": "basınç", "kuyruk": "kuyruk", "bekleme_farki": "bekleme farkı"}

df = pd.read_csv(config.RESULTS_DIR / "summary_all.csv")
y = df[(df.senaryo == "S0_yogun") & df.tohum.isin(SEEDS)]


def seri(yontem, odul="-"):
    """Bir yöntemin S0_yogun test tohumu başına ort. toplam beklemesi (DQN: 3 eğitim tohumunun ortalaması)."""
    d = y[(y.yontem == yontem) & (y.odul == odul)]
    s = d.groupby("tohum")[M].mean()  # DQN: 3 eğitim tohumunun ortalaması; diğerleri tek satır
    assert list(s.index) == SEEDS, (yontem, odul, list(s.index))
    if yontem == "dqn_yogun":
        assert (d.groupby("tohum").size() == 3).all()
    return s

S = {"Kural tabanlı": seri("kural_tabanli"), "GA (yoğunda eğitildi)": seri("genetik_algoritma_yogun"),
     "Webster (yoğun için hesaplandı)": seri("webster_yogun")}
for r in ["basinc", "kuyruk", "bekleme_farki"]:
    S[f"DQN {ODUL_AD[r]} (yoğunda eğitildi)"] = seri("dqn_yogun", r)

ciftler = [("GA (yoğunda eğitildi)", "Kural tabanlı")]
ciftler += [(f"DQN {ODUL_AD[r]} (yoğunda eğitildi)", "Kural tabanlı") for r in ODUL_AD]
ciftler += [(f"DQN {ODUL_AD[r]} (yoğunda eğitildi)", "GA (yoğunda eğitildi)") for r in ODUL_AD]
ciftler += [("Webster (yoğun için hesaplandı)", "Kural tabanlı")]

rows = []
for a, b in ciftler:
    d = (S[a] - S[b]).values
    rows.append({"yontem": a, "karsilastirilan": b, "yontem_ort_sn": S[a].mean(), "karsilastirilan_ort_sn": S[b].mean(),
                 "ort_fark_sn": d.mean(), "fark_yuzde": 100 * d.mean() / S[b].mean(),
                 "daha_iyi_tohum": f"{int((d < 0).sum())}/10", "p_wilcoxon": wilcoxon_exact(d)})
t = pd.DataFrame(rows)
t["p_holm"] = holm(t.p_wilcoxon)
t["sonuc"] = np.where(t.p_holm >= 0.05, "fark anlamlı değil",
                      np.where(t.ort_fark_sn < 0, "daha iyi", "daha kötü"))
t.round(4).to_csv(TAB / "tablo_yogun_testleri.csv", index=False)

# DQN yoğun: eğitim tohumu başına (her model 10 test tohumunun ortalaması)
rows = []
for r in ["basinc", "kuyruk", "bekleme_farki"]:
    d = y[(y.yontem == "dqn_yogun") & (y.odul == r)]
    per = d.groupby("egitim_tohumu").agg(bekleme=(M, "mean"), giremeyen=("giremeyen_arac", "mean"),
                                         max_yesil=("max_yesil_sn", "max"), n=("tohum", "count"))
    assert (per.n == 10).all()
    for e, p in per.iterrows():
        rows.append({"odul": ODUL_AD[r], "egitim_tohumu": e, "ort_toplam_bekleme_sn": p.bekleme,
                     "ort_giremeyen_arac": p.giremeyen, "max_yesil_sn": p.max_yesil})
    rows.append({"odul": ODUL_AD[r], "egitim_tohumu": "ortalama [en küçük–en büyük]",
                 "ort_toplam_bekleme_sn": f"{per.bekleme.mean():.2f} [{per.bekleme.min():.2f}–{per.bekleme.max():.2f}]",
                 "ort_giremeyen_arac": f"{per.giremeyen.mean():.1f} [{per.giremeyen.min():.1f}–{per.giremeyen.max():.1f}]",
                 "max_yesil_sn": per.max_yesil.max()})
u = pd.DataFrame(rows)
u.to_csv(TAB / "tablo_yogun_tohum.csv", index=False, float_format="%.2f")
print(t.round(4).to_string()); print(u.to_string())

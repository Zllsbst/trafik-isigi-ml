"""Makale tabloları: results/summary_all.csv ve results/timeseries/ dosyalarından baştan üretilir.

Çalıştırma (proje kökünden): .\\.venv\\Scripts\\python.exe src\\analysis\\make_tables.py
Çıktı: paper/tables/*.csv ve *.tex
  tablo_s0_karsilastirma   S0'da yöntemler: ortalama ± %95 GA, baz yönteme göre değişim, Wilcoxon p
  tablo_soklar             S1–S3: zirve kuyruk, bozulma %, toparlanma süresi, şok alanı
  tablo_adalet             S0'da kol başına ort. toplam bekleme ve en uzun kırmızı
  tablo_egitim_suresi      GA, Q-Learning ve DQN eğitim süreleri
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # src/

import config  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from analysis.labels import L, method_label  # noqa: E402
from analysis.stats import ci95, wilcoxon_exact  # noqa: E402

BASELINE = "sabit_zamanli"
MAIN_METRICS = ["ort_toplam_bekleme_sn", "ort_bekleme_sn", "gecen_arac", "giremeyen_arac",
                "ort_duran_arac", "toplam_co2_mg", "kol_bekleme_farki_sn", "max_kirmizi_sn"]
TS_DIR = config.RESULTS_DIR / "timeseries"
OUT = config.TABLES_DIR


def load_summary():
    df = pd.read_csv(config.RESULTS_DIR / "summary_all.csv")
    df = df[df.tohum.isin(config.TEST_SEEDS)]  # yalnızca test tohumları
    df["odul"] = df["odul"].fillna("-")
    for c in ("toplam_co2_mg", "toplam_yakit_mg"):
        if c in df:
            df[c] = df[c] / 1e6  # mg -> kg
    return df


def method_order(df):
    order = ["sabit_zamanli", "genetik_algoritma", "kural_tabanli", "q_learning", "dqn"]
    keys = df[["yontem", "odul"]].drop_duplicates()
    keys["o"] = keys.yontem.map({m: i for i, m in enumerate(order)}).fillna(99)
    return [tuple(x) for x in keys.sort_values(["o", "odul"])[["yontem", "odul"]].values]


def fmt(mean, ci, digits=1):
    return f"{mean:.{digits}f} ± {ci:.{digits}f}"


def save(table: pd.DataFrame, name: str, caption: str):
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / f"{name}.csv", index=False)
    latex = table.to_latex(index=False, escape=True, column_format="l" + "r" * (len(table.columns) - 1))
    latex = (f"% {caption}\n% Üreten: src/analysis/make_tables.py\n" + latex)
    (OUT / f"{name}.tex").write_text(latex, encoding="utf-8")
    print(f"yazıldı: {name}  ({caption})")


# ----------------------------------------------------------------------------
def table_s0(df):
    s0 = df[df.senaryo == "S0_normal"]
    base = s0[s0.yontem == BASELINE].set_index("tohum")
    rows = []
    for m, r in method_order(s0):
        g = s0[(s0.yontem == m) & (s0.odul == r)].set_index("tohum")
        row = {L("yontem"): method_label(m, r)}
        for c in MAIN_METRICS:
            row[L(c)] = fmt(g[c].mean(), ci95(g[c]), 2 if c == "toplam_co2_mg" else 1)
        if m != BASELINE and len(base):
            common = g.index.intersection(base.index)
            d = g.loc[common, "ort_toplam_bekleme_sn"] - base.loc[common, "ort_toplam_bekleme_sn"]
            row[L("degisim")] = f"{100 * d.mean() / base.loc[common, 'ort_toplam_bekleme_sn'].mean():+.1f}"
            row[L("p")] = f"{wilcoxon_exact(d.values):.3f}"
        else:
            row[L("degisim")], row[L("p")] = "—", "—"
        rows.append(row)
    seeds = sorted(s0.tohum.unique())
    save(pd.DataFrame(rows), "tablo_s0_karsilastirma",
         f"S0 normal, test tohumları {seeds[0]}–{seeds[-1]} (n={len(seeds)}); değişim ve p ort. toplam bekleme için")


# ----------------------------------------------------------------------------
def recovery_time(shock: pd.DataFrame, normal: pd.DataFrame, window_s=60) -> float:
    """Şok bittikten sonra duran araç sayısının normal seviyenin %10 yakınına dönme süresi (sn).

    İki seri 60 sn'lik kayan ortalama ile yumuşatılır (5 sn'lik adımlar gürültülü).
    Koşul: şoklu ≤ 1.1 × normal + 1 araç. Hiç sağlanmazsa NaN (toparlanmadı).
    """
    k = max(1, int(window_s / (shock.t.iloc[1] - shock.t.iloc[0])))
    a = shock.set_index("t").duran_arac.rolling(k, min_periods=1).mean()
    b = normal.set_index("t").duran_arac.rolling(k, min_periods=1).mean()
    after = a.index[a.index >= config.SHOCK_END]
    ok = [t for t in after if a[t] <= 1.1 * b.get(t, np.nan) + 1]
    return float(ok[0] - config.SHOCK_END) if ok else float("nan")


def read_ts(scenario, m, r, seed):
    p = TS_DIR / f"{scenario}__{m}__{r}__{seed}.csv"
    return pd.read_csv(p) if p.exists() else None


def table_shocks(df):
    s0 = df[df.senaryo == "S0_normal"]
    rows = []
    for sc in [s for s in config.SCENARIOS if s != "S0_normal"]:
        d = df[df.senaryo == sc]
        if d.empty:
            continue
        for m, r in method_order(d):
            g = d[(d.yontem == m) & (d.odul == r)].set_index("tohum")
            n = s0[(s0.yontem == m) & (s0.odul == r)].set_index("tohum")
            common = g.index.intersection(n.index)
            bozulma = 100 * (g.loc[common, "ort_toplam_bekleme_sn"] - n.loc[common, "ort_toplam_bekleme_sn"]) \
                / n.loc[common, "ort_toplam_bekleme_sn"]
            rec = []
            for s in common:
                a, b = read_ts(sc, m, r, s), read_ts("S0_normal", m, r, s)
                if a is not None and b is not None:
                    rec.append(recovery_time(a, b))
            rec = np.array(rec)
            n_fail = int(np.isnan(rec).sum())
            rec_txt = fmt(np.nanmean(rec), ci95(rec), 0) if len(rec) and n_fail < len(rec) else L("toparlanmadi")
            if n_fail and n_fail < len(rec):
                rec_txt += f" ({n_fail}/{len(rec)} {L('toparlanmadi')})"
            rows.append({
                "Senaryo": L(sc), L("yontem"): method_label(m, r),
                L("zirve_kuyruk_sok"): fmt(g.zirve_kuyruk_sok.mean(), ci95(g.zirve_kuyruk_sok)),
                L("bozulma_yuzde"): fmt(bozulma.mean(), ci95(bozulma)) if len(common) else "—",
                L("toparlanma_sn"): rec_txt,
                L("sok_alan_arac_sn"): fmt(g.sok_alan_arac_sn.mean(), ci95(g.sok_alan_arac_sn), 0),
            })
    if rows:
        save(pd.DataFrame(rows), "tablo_soklar",
             f"Şok senaryoları, şok aralığı {config.SHOCK_START}–{config.SHOCK_END} sn; bozulma = (şoklu − S0) / S0, "
             "aynı yöntem ve tohum, ort. toplam bekleme")


# ----------------------------------------------------------------------------
def table_fairness(df):
    s0 = df[df.senaryo == "S0_normal"]
    wait_cols = sorted(c for c in s0.columns if c.startswith("kol_") and c.endswith("_ort_toplam_bekleme_sn"))
    red_cols = sorted(c for c in s0.columns if c.startswith("kol_") and c.endswith("_max_kirmizi_sn"))
    rows = []
    for m, r in method_order(s0):
        g = s0[(s0.yontem == m) & (s0.odul == r)]
        row = {L("yontem"): method_label(m, r)}
        for c in wait_cols:
            arm = c[len("kol_"):-len("_ort_toplam_bekleme_sn")]
            row[f"{L(arm)}: bekleme (sn)"] = fmt(g[c].mean(), ci95(g[c]))
        for c in red_cols:
            arm = c[len("kol_"):-len("_max_kirmizi_sn")]
            row[f"{L(arm)}: en uzun kırmızı (sn)"] = f"{g[c].mean():.0f}"
        rows.append(row)
    save(pd.DataFrame(rows), "tablo_adalet", "S0 normal, kol başına ort. toplam bekleme ve en uzun kırmızı süre")


# ----------------------------------------------------------------------------
def table_training_time():
    rows = []
    ga = config.MODELS_DIR / "ga_best.json"
    if ga.exists():
        d = json.loads(ga.read_text(encoding="utf-8"))
        rows.append({L("yontem"): L("genetik_algoritma"), L("egitim_suresi_dk"): d["sure_dk"],
                     "Simülasyon": d["farkli_birey_sayisi"] * len(d["uygunluk_tohumlari"])})
    for p in sorted((config.RESULTS_DIR / "learning").glob("*.csv")):
        if "_duman" in p.stem:
            continue
        algo, reward = p.stem.split("_", 1)
        c = pd.read_csv(p)
        rows.append({L("yontem"): method_label("q_learning" if algo == "qlearning" else "dqn", reward),
                     L("egitim_suresi_dk"): round(c.sure_sn.sum() / 60, 1), "Simülasyon": len(c)})
    if rows:
        save(pd.DataFrame(rows), "tablo_egitim_suresi",
             "Eğitim süresi (duvar saati; paralel koşulduğu için süreç başına süre), simülasyon sayısı")


if __name__ == "__main__":
    df = load_summary()
    table_s0(df)
    table_shocks(df)
    table_fairness(df)
    table_training_time()

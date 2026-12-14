"""Makale grafikleri: results/ altındaki dosyalardan baştan üretilir, elle çizim yok.

Çalıştırma (proje kökünden): .\\.venv\\Scripts\\python.exe src\\analysis\\make_figures.py
Çıktı: paper/figures/*.pdf ve paper/figures/README.md (her grafiğin kaynağı)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # src/

import config  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from analysis.labels import L, method_label  # noqa: E402
from analysis.make_tables import load_summary, method_order, read_ts  # noqa: E402
from analysis.stats import ci95  # noqa: E402

ONE_COL, TWO_COL = 3.5, 7.16  # IEEE sütun genişliği (inç)
OUT = config.FIGURES_DIR
# Renk körü dostu Okabe–Ito paleti; her yöntemin rengi bütün grafiklerde aynı
COLORS = {"sabit_zamanli": "#000000", "webster": "#999999", "genetik_algoritma": "#E69F00",
          "kural_tabanli": "#56B4E9", "q_learning": "#009E73", "dqn": "#D55E00"}
REWARD_STYLE = {"-": "-", "bekleme_farki": "-", "kuyruk": "--", "basinc": ":"}
REWARD_HATCH = {"-": "", "bekleme_farki": "", "kuyruk": "//", "basinc": ".."}

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False})
NOTES = []


def save(fig, name, note):
    """Şekli PDF olarak kaydeder ve README notunu listeye ekler."""
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    NOTES.append((f"{name}.pdf", note))
    print("yazıldı:", name)


def seeds_txt(seeds):
    s = sorted(seeds)
    return f"{s[0]}–{s[-1]} (n={len(s)})" if s else "-"


# ----------------------------------------------------------------------------
def fig_comparison(df, metric="ort_toplam_bekleme_sn"):
    """S0: yöntem karşılaştırma çubukları, %95 güven aralıklı."""
    s0 = df[df.senaryo == "S0_normal"]
    keys = method_order(s0)
    means = [s0[(s0.yontem == m) & (s0.odul == r)][metric].mean() for m, r in keys]
    cis = [ci95(s0[(s0.yontem == m) & (s0.odul == r)][metric]) for m, r in keys]
    fig, ax = plt.subplots(figsize=(ONE_COL, 2.4))
    y = np.arange(len(keys))
    ax.barh(y, means, xerr=cis, color=[COLORS.get(m, "grey") for m, _ in keys],
            hatch=None, edgecolor="white", capsize=2)
    for i, (m, r) in enumerate(keys):
        ax.patches[i].set_hatch(REWARD_HATCH.get(r, ""))
    ax.set_yticks(y, [method_label(m, r) for m, r in keys])
    ax.invert_yaxis()
    ax.set_xlabel(L(metric))
    if max(means) / max(1e-9, min(means)) > 20:
        ax.set_xscale("log")
    save(fig, f"karsilastirma_{metric}",
         f"S0 normal, test tohumları {seeds_txt(s0.tohum.unique())}; çubuk = ortalama, hata çubuğu = %95 GA.")


def fig_shock_timeseries(df):
    """Her şok senaryosu için duran araç sayısı: ortalama ± %95 GA gölge, şok aralığı işaretli.

    Kalabalık olmasın diye her RL algoritmasının yalnızca S0'da en iyi ödül tanımı çizilir.
    """
    s0 = df[df.senaryo == "S0_normal"]
    keys = []
    for m, r in method_order(s0):
        if m in ("q_learning", "dqn"):
            best = s0[s0.yontem == m].groupby("odul").ort_toplam_bekleme_sn.mean().idxmin()
            if r != best:
                continue
        keys.append((m, r))
    scen = [s for s in ["S1_yogunluk", "S2_tek_kol", "S3_k4"] if (df.senaryo == s).any()]
    if not scen:
        return
    fig, axes = plt.subplots(1, len(scen), figsize=(TWO_COL, 2.2), sharey=True, squeeze=False)
    for ax, sc in zip(axes[0], scen):
        for m, r in keys:
            series = [read_ts(sc, m, r, s) for s in config.TEST_SEEDS]
            series = [x for x in series if x is not None]
            if not series:
                continue
            # 60 sn kayan ortalama: sabit programın çevrim dalgalanması grafiği boğmasın
            mat = np.array([x.duran_arac.rolling(12, min_periods=1).mean().values for x in series])
            t = series[0].t.values
            mean = mat.mean(0)
            half = np.array([ci95(mat[:, j]) for j in range(mat.shape[1])]) if len(series) > 1 else 0
            ax.plot(t, mean, color=COLORS.get(m), lw=0.8, label=method_label(m, r))
            ax.fill_between(t, np.maximum(0, mean - half), mean + half, color=COLORS.get(m), alpha=0.2, lw=0)
        ax.axvspan(config.SHOCK_START, config.SHOCK_END, color="grey", alpha=0.15, lw=0, label=L("sok_araligi"))
        ax.set_title(L(sc), fontsize=8)
        ax.set_xlabel(L("zaman_sn"))
    axes[0][0].set_ylabel(L("duran_arac"))
    axes[0][-1].legend(loc="upper right", frameon=False)
    save(fig, "sok_zaman_serisi",
         f"Şok senaryoları, test tohumları {seeds_txt(config.TEST_SEEDS)}; 60 sn kayan ortalama; "
         "çizgi = tohum ortalaması, gölge = %95 GA; "
         f"gri bant = şok aralığı {config.SHOCK_START}–{config.SHOCK_END} sn; RL için S0'daki en iyi ödül.")


def fig_learning_curves():
    """Öğrenme eğrisi: 10 bölümde bir yapılan açgözlü değerlendirmeler (ε = 0, eğitim tohumu RL_EVAL_SEED).
    Çizgi = 5 eğitim tohumunun medyanı, gölge = en küçük–en büyük."""
    # yoğun talep ek deneyinin eğrileri (dqn_yogun_*) ayrı talepte değerlendirildi, bu şekle girmez
    files = [p for p in sorted((config.RESULTS_DIR / "learning").glob("*_deger.csv"))
             if "_duman" not in p.stem and "_yogun_" not in p.stem]
    if not files:
        return
    rows = []
    for p in files:
        algo, rest = p.stem.split("_", 1)            # q_kuyruk_0_deger / dqn_bekleme_farki_1_deger
        reward, seed = rest[:-len("_deger")].rsplit("_", 1)
        c = pd.read_csv(p)
        c["yontem"] = "q_learning" if algo == "q" else "dqn"
        c["odul"], c["egitim_tohumu"] = reward, seed
        rows.append(c)
    d = pd.concat(rows)
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL, 2.2), sharey=True)
    for ax, m in zip(axes, ["q_learning", "dqn"]):
        for r, g in d[d.yontem == m].groupby("odul"):
            st = g.groupby("bolum").ort_toplam_bekleme_sn.agg(["median", "min", "max"])
            ax.plot(st.index, st["median"], ls=REWARD_STYLE.get(r, "-"), color=COLORS[m], lw=1, label=L(r))
            ax.fill_between(st.index, st["min"], st["max"], color=COLORS[m], alpha=0.12, lw=0)
        ax.set_title(L(m), fontsize=8)
        ax.set_xlabel(L("bolum"))
        ax.set_yscale("log")  # tek bir kilitlenen değerlendirme (~1000 sn) düz kısmı görünmez yapmasın
        ax.legend(frameon=False)
    axes[0].set_ylabel(L("ort_toplam_bekleme_sn") + ", log")
    save(fig, "ogrenme_egrileri",
         f"Açgözlü değerlendirme (ε = 0) her {config.RL_EVAL_EVERY} bölümde, eğitim tohumu {config.RL_EVAL_SEED}; "
         "çizgi = 5 bağımsız eğitimin (eğitim tohumu 1–5) medyanı, gölge = en küçük–en büyük; y ekseni logaritmik; "
         f"Q-Learning ε ilk %{int(100 * config.QL_EPS_DECAY_FRAC)} bölümde, DQN ilk %{int(100 * config.DQN_EPS_DECAY_FRAC)} adımda 1.0→0.05.")

def fig_ga_convergence():
    """GA yakınsama şekli: nesil başına en iyi ve ortalama uygunluk."""
    p = config.RESULTS_DIR / "ga_yakinsama.csv"
    if not p.exists():
        return
    h = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(ONE_COL, 2.2))
    ax.plot(h.nesil, h.en_iyi, color=COLORS["genetik_algoritma"], lw=1.2, label=L("en_iyi"))
    ax.plot(h.nesil, h.ortalama, color=COLORS["genetik_algoritma"], lw=0.8, ls="--", label=L("ortalama"))
    ax.set_xlabel(L("nesil"))
    ax.set_ylabel(L("uygunluk"))
    ax.set_yscale("log")
    ax.legend(frameon=False)
    best = json.loads((config.MODELS_DIR / "ga_best.json").read_text(encoding="utf-8"))
    save(fig, "ga_yakinsama",
         f"GA, uygunluk tohumları {best['uygunluk_tohumlari']}; en iyi birey {best['en_iyi_birey']} sn.")


def fig_fairness(df):
    """Adalet şekli: S0'da kol başına ort. toplam bekleme, %95 GA."""
    s0 = df[df.senaryo == "S0_normal"]
    cols = sorted(c for c in s0.columns if c.startswith("kol_") and c.endswith("_ort_toplam_bekleme_sn"))
    arms = [c[len("kol_"):-len("_ort_toplam_bekleme_sn")] for c in cols]
    keys = method_order(s0)
    fig, ax = plt.subplots(figsize=(TWO_COL, 2.2))
    width = 0.8 / max(1, len(keys))
    x = np.arange(len(arms))
    for i, (m, r) in enumerate(keys):
        g = s0[(s0.yontem == m) & (s0.odul == r)]
        ax.bar(x + i * width, [g[c].mean() for c in cols], width, yerr=[ci95(g[c]) for c in cols],
               color=COLORS.get(m), hatch=REWARD_HATCH.get(r, ""), edgecolor="white", capsize=1.5,
               label=method_label(m, r))
    ax.set_xticks(x + width * (len(keys) - 1) / 2, [L(a) for a in arms])
    ax.set_ylabel(L("ort_toplam_bekleme_sn"))
    ax.set_yscale("log")
    ax.legend(frameon=False, ncol=3)
    save(fig, "adalet_kol_bekleme",
         f"S0 normal, test tohumları {seeds_txt(s0.tohum.unique())}; kol başına ort. toplam bekleme, %95 GA.")


def write_readme():
    lines = ["# Grafik notları", "",
             "Bu dosya `src/analysis/make_figures.py` tarafından üretilir, elle düzenleme.", "",
             "| Dosya | Not |", "|---|---|"]
    lines += [f"| `{f}` | {n} |" for f, n in NOTES]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def fig_sensor_breakdown(df):
    """S3 kırılma: x = bozuk şerit sayısı k (0 = S0 normal), y = ort. toplam bekleme; GA ve Webster yatay çizgi."""
    levels = [(0, "S0_normal")] + [(k, f"S3_k{k}") for k in config.S3_K_LEVELS]
    fig, ax = plt.subplots(figsize=(ONE_COL, 2.6))
    ks = [k for k, _ in levels]
    for b, ls in [("genetik_algoritma", "-"), ("webster", "--")]:
        g = df[(df.senaryo == "S0_normal") & (df.yontem == b)].ort_toplam_bekleme_sn
        if len(g):
            m, h = g.mean(), ci95(g)
            ax.axhline(m, color=COLORS[b], ls=ls, lw=1, label=L(b) + " (sensörsüz)")
            ax.axhspan(m - h, m + h, color=COLORS[b], alpha=0.15, lw=0)
    for m, r in method_order(df[df.senaryo == "S0_normal"]):
        if m not in ("kural_tabanli", "q_learning", "dqn"):
            continue
        means, half = [], []
        for _, sc in levels:
            g = df[(df.senaryo == sc) & (df.yontem == m) & (df.odul == r)].ort_toplam_bekleme_sn
            means.append(g.mean()); half.append(ci95(g) if len(g) > 1 else 0)
        means, half = np.array(means), np.array(half)
        ax.plot(ks, means, color=COLORS[m], ls=REWARD_STYLE.get(r, "-"), marker="o", ms=2.5, lw=1,
                label=method_label(m, r))
        ax.fill_between(ks, means - half, means + half, color=COLORS[m], alpha=0.12, lw=0)
    ax.set_yscale("log")
    ax.set_xticks(ks)
    ax.set_xlabel(L("k_bozuk"))
    ax.set_ylabel(L("ort_toplam_bekleme_sn") + ", log")
    ax.legend(frameon=False, fontsize=5.5, ncol=2, loc="upper left")
    save(fig, "sensor_kirilma",
         "S3 sensör arızası, test tohumları 101–110; k = şok aralığında (1200–1500 sn) gözlemi 0'a sabitlenen şerit "
         "sayısı, şeritler her test tohumunda o tohumdan rastgele seçilir; k=0 = S0 normal. Çizgi = ortalama, gölge = "
         "%95 GA (Q-Learning/DQN: 5 eğitim tohumunun ortalaması üzerinden). GA ve Webster sensör kullanmaz: yatay çizgi "
         "(S0 değeri). y ekseni logaritmik.")


REWARD_COLORS = {"basinc": "#CC79A7", "bekleme_farki": "#0072B2", "kuyruk": "#009E73"}
METHOD_MARKERS = {"sabit_zamanli": "s", "webster": "D", "genetik_algoritma": "P", "kural_tabanli": "^",
                  "q_learning": "o", "dqn": "X"}


def fig_robustness_profile(df):
    """Dayanıklılık profili: x = S1 bozulma %, y = S3 (k=4) bozulma %; her (yöntem, ödül) bir nokta.
    Bozulma, aynı test tohumunun S0 sonucuna göre; nokta = test tohumu ortalaması, çubuk = %95 GA."""
    s0 = df[df.senaryo == "S0_normal"]

    def boz(sc, m, r):
        """Test tohumu başına bozulma yüzdesi: (şoklu − aynı tohumun S0'ı) / S0 × 100."""
        a = df[(df.senaryo == sc) & (df.yontem == m) & (df.odul == r)].set_index("tohum").ort_toplam_bekleme_sn
        b = s0[(s0.yontem == m) & (s0.odul == r)].set_index("tohum").ort_toplam_bekleme_sn
        c = a.index.intersection(b.index)
        return 100 * (a[c] - b[c]) / b[c]

    fig, ax = plt.subplots(figsize=(ONE_COL, 2.8))
    for m, r in method_order(s0):
        x, y = boz("S1_yogunluk", m, r), boz("S3_k4", m, r)
        if not len(x) or not len(y):
            continue
        col = REWARD_COLORS.get(r, COLORS.get(m, "grey"))
        ax.errorbar(x.mean(), y.mean(), xerr=ci95(x), yerr=ci95(y), fmt=METHOD_MARKERS.get(m, "o"), color=col,
                    ms=5, mec="black", mew=0.4, elinewidth=0.6, capsize=1.5, label=method_label(m, r))
    ax.set_xscale("log")
    ax.set_xlabel("S1 bozulma (%), log")
    ax.set_ylabel("S3 (k=4) bozulma (%)")
    ax.axhline(0, color="grey", lw=0.5, ls=":")
    ax.legend(frameon=False, fontsize=5, ncol=2, loc="upper left", handletextpad=0.3, columnspacing=0.6)
    save(fig, "dayaniklilik_profili",
         "Dayanıklılık profili, test tohumları 101–110: x = S1 (tüm kollar ×2) bozulması, y = S3 (4 şerit sensörü "
         "bozuk, şeritler tohumdan rastgele) bozulması; bozulma = (şoklu − S0) / S0, aynı yöntem ve tohum, ort. toplam "
         "bekleme. İşaret = yöntem, renk = ödül tanımı (Q-Learning/DQN; 5 eğitim tohumunun ortalaması), çubuk = %95 GA. "
         "Sabit, Webster ve GA sensör kullanmaz: S3 bozulması 0. Sol alt köşe = iki şoka da dayanıklı.")


if __name__ == "__main__":
    df = load_summary()
    fig_comparison(df, "ort_toplam_bekleme_sn")
    fig_comparison(df, "toplam_co2_mg")
    fig_shock_timeseries(df)
    fig_learning_curves()
    fig_ga_convergence()
    fig_fairness(df)
    fig_sensor_breakdown(df)
    fig_robustness_profile(df)
    write_readme()

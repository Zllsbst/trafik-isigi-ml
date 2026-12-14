"""Makale tabloları: results/summary_all.csv ve results/timeseries/ dosyalarından baştan üretilir.

Çalıştırma (proje kökünden): .\\.venv\\Scripts\\python.exe src\\analysis\\make_tables.py
Çıktı: paper/tables/*.csv ve *.tex
  tablo_s0_karsilastirma   S0'da yöntemler: ortalama ± %95 GA; sabit ve Webster'a göre % değişim,
                           eşleştirilmiş Wilcoxon p (Holm düzeltmeli, her baz için ayrı aile)
  tablo_soklar             S1, S2, S3_k*: zirve kuyruk, bozulma %, toparlanma süresi (sansürlü), şok alanı
  tablo_egitim_tohumu      Q-Learning/DQN: her bağımsız eğitim tohumunun S0 sonucu (eğitim değişkenliği)
  tablo_sensor             S3: yöntem × bozuk şerit sayısı k (0 = S0 normal), mutlak ort. toplam bekleme
  tablo_sensor_kirilma     sensörlü her yöntem için GA'dan / Webster'dan anlamlı kötü olduğu ilk k
                           (eşleştirilmiş Wilcoxon, Holm), ayrıca anlamlı iyi olduğu son k
  tablo_odul_sok           Q-Learning/DQN × 3 ödül × S0/S1/S2/S3(k=4): eğitim tohumları arası ort. ± std
  tablo_talep              az / normal / yoğun talepte bütün yöntemler (modeller normal talepte eğitildi)
  tablo_adalet             S0'da kol başına ort. toplam bekleme ve en uzun kırmızı
  tablo_egitim_suresi      GA, Q-Learning ve DQN eğitim süreleri
Şartname bölüm 9. Q-Learning/DQN satırları: her test tohumunda 3 eğitim tohumu modelinin ortalaması
(eşleştirme test tohumu üzerinden). Rastgele politika tablolara girmez (yalnızca sağlık kontrolü).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # src/

import config  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from analysis.labels import L, method_label  # noqa: E402
from analysis.stats import mannwhitney_exact  # noqa: E402
from analysis.stats import ci95, holm, wilcoxon_exact  # noqa: E402

BASELINE = "sabit_zamanli"
BASELINES = ["sabit_zamanli", "webster"]
RECOVERY_HOLD_S = 60    # toparlanma: 60 sn kayan ortalama ...
RECOVERY_RATIO = 1.10   # ... aynı tohumun normal ortalamasının %110'u altında, 60 sn boyunca kalmalı
MAIN_METRICS = ["ort_toplam_bekleme_sn", "ort_bekleme_sn", "gecen_arac", "giremeyen_arac",
                "ort_duran_arac", "toplam_co2_mg", "kol_bekleme_farki_sn", "max_kirmizi_sn"]
TS_DIR = config.RESULTS_DIR / "timeseries"
OUT = config.TABLES_DIR


def load_summary(per_train_seed=False):
    """Test tohumlarındaki sonuçlar. per_train_seed=False: RL'de eğitim tohumları test tohumu başına ortalanır."""
    df = pd.read_csv(config.RESULTS_DIR / "summary_all.csv")
    df = df[df.tohum.isin(config.TEST_SEEDS) & (df.yontem != "rastgele")]
    df["odul"] = df["odul"].fillna("-")
    df["egitim_tohumu"] = df.get("egitim_tohumu", "-")
    df["egitim_tohumu"] = df["egitim_tohumu"].fillna("-").astype(str)
    if "kopya_S0" not in df:
        df["kopya_S0"] = False
    for c in ("toplam_co2_mg", "toplam_yakit_mg"):
        if c in df:
            df[c] = df[c] / 1e6  # mg -> kg
    if per_train_seed:
        return df
    num = df.select_dtypes("number").columns.difference(["tohum"])
    keys = ["senaryo", "yontem", "odul", "tohum"]
    agg = df.groupby(keys)[list(num)].mean().reset_index()
    agg["kopya_S0"] = df.groupby(keys)["kopya_S0"].first().values
    agg["n_egitim"] = df.groupby(keys).size().values
    return agg


def method_order(df):
    """Tablolarda yöntem sırası: (yöntem, ödül) çiftleri."""
    order = ["sabit_zamanli", "webster", "genetik_algoritma", "kural_tabanli", "q_learning", "dqn"]
    keys = df[["yontem", "odul"]].drop_duplicates()
    keys["o"] = keys.yontem.map({m: i for i, m in enumerate(order)}).fillna(99)
    return [tuple(x) for x in keys.sort_values(["o", "odul"])[["yontem", "odul"]].values]


def fmt(mean, ci, digits=1):
    return f"{mean:.{digits}f} ± {ci:.{digits}f}"


def save(table: pd.DataFrame, name: str, caption: str):
    """Tabloyu CSV ve LaTeX olarak yazar; notu (caption) LaTeX dosyasının başına yorum satırı olarak ekler."""
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / f"{name}.csv", index=False)
    latex = table.to_latex(index=False, escape=True, column_format="l" + "r" * (len(table.columns) - 1))
    latex = (f"% {caption}\n% Üreten: src/analysis/make_tables.py\n" + latex)
    (OUT / f"{name}.tex").write_text(latex, encoding="utf-8")
    print(f"yazıldı: {name}  ({caption})")


# ----------------------------------------------------------------------------
def table_s0(df):
    """S0 karşılaştırma tablosu: ölçütler + sabit ve Webster'a göre değişim ve Holm p."""
    s0 = df[df.senaryo == "S0_normal"]
    keys = method_order(s0)
    rows = [{L("yontem"): method_label(m, r)} for m, r in keys]
    for row, (m, r) in zip(rows, keys):
        g = s0[(s0.yontem == m) & (s0.odul == r)]
        for c in MAIN_METRICS:
            row[L(c)] = fmt(g[c].mean(), ci95(g[c]), 2 if c == "toplam_co2_mg" else 1)
    for b in BASELINES:
        base = s0[s0.yontem == b].set_index("tohum")
        pvals = []
        for row, (m, r) in zip(rows, keys):
            g = s0[(s0.yontem == m) & (s0.odul == r)].set_index("tohum")
            if m == b or base.empty:
                row[f"{L(b)}: değişim (%)"] = "—"
                pvals.append(np.nan)
                continue
            common = g.index.intersection(base.index)
            d = g.loc[common, "ort_toplam_bekleme_sn"] - base.loc[common, "ort_toplam_bekleme_sn"]
            row[f"{L(b)}: değişim (%)"] = f"{100 * d.mean() / base.loc[common, 'ort_toplam_bekleme_sn'].mean():+.1f}"
            pvals.append(wilcoxon_exact(d.values))
        for row, p_raw, p_adj in zip(rows, pvals, holm(pvals)):
            row[f"{L(b)}: p (Holm)"] = "—" if np.isnan(p_raw) else f"{p_adj:.3f}"
    seeds = sorted(s0.tohum.unique())
    save(pd.DataFrame(rows), "tablo_s0_karsilastirma",
         f"S0 normal, test tohumları {seeds[0]}–{seeds[-1]} (n={len(seeds)}); değişim ve p ort. toplam bekleme için; "
         "eşleştirilmiş tam Wilcoxon, her baz yöntem için Holm düzeltmesi; Q-Learning/DQN = 3 eğitim tohumu ortalaması")


def table_train_seeds():
    """Şartname 9: eğitim tohumları arasındaki değişkenlik (S0, test tohumları)."""
    d = load_summary(per_train_seed=True)
    d = d[(d.senaryo == "S0_normal") & d.yontem.isin(["q_learning", "dqn"])]
    if d.empty:
        return
    rows = []
    for (m, r, e), g in d.groupby(["yontem", "odul", "egitim_tohumu"]):
        rows.append({L("yontem"): method_label(m, r), "Eğitim tohumu": e,
                     L("ort_toplam_bekleme_sn"): fmt(g.ort_toplam_bekleme_sn.mean(), ci95(g.ort_toplam_bekleme_sn)),
                     L("gecen_arac"): fmt(g.gecen_arac.mean(), ci95(g.gecen_arac), 0), "n": len(g)})
    save(pd.DataFrame(rows), "tablo_egitim_tohumu",
         "S0 normal, test tohumları; her bağımsız eğitim tohumunun modeli ayrı (eğitim değişkenliği)")


# ----------------------------------------------------------------------------
def recovery_time(shock: pd.DataFrame, normal: pd.DataFrame) -> float:
    """Şartname 9: şok bittikten sonra, duran araç sayısının 60 sn kayan ortalaması, aynı tohumun normal
    koşusunun ortalamasının %110'unun altına iner ve 60 sn boyunca orada kalırsa toparlanmış sayılır.
    Dönen değer: şok bitişinden bu 60 sn'lik dönemin başına kadar geçen süre (sn).
    Simülasyon bitene kadar sağlanmazsa NaN (sansürlü: "toparlanmadı")."""
    dt = shock.t.iloc[1] - shock.t.iloc[0]
    k = max(1, int(RECOVERY_HOLD_S / dt))
    a = shock.set_index("t").duran_arac.rolling(k, min_periods=1).mean()
    limit = RECOVERY_RATIO * normal.duran_arac.mean()
    after = a[a.index >= config.SHOCK_END]
    ok = (after <= limit).values
    for i in range(len(ok) - k + 1):
        if ok[i:i + k].all():
            return float(after.index[i] - config.SHOCK_END)
    return float("nan")


def _ts_path(scenario, m, r, seed, e=None):
    return TS_DIR / (f"{scenario}__{m}__{r}__{seed}" + (f"__e{e}" if e not in (None, "-") else "") + ".csv")


def read_ts(scenario, m, r, seed, e=None):
    """Zaman serisi. RL'de e verilmezse eğitim tohumlarının ortalaması alınır."""
    p = _ts_path(scenario, m, r, seed, e)
    if p.exists():
        return pd.read_csv(p)
    if e is None:
        parts = [pd.read_csv(q) for q in sorted(TS_DIR.glob(f"{scenario}__{m}__{r}__{seed}__e*.csv"))]
        if parts:
            out = parts[0].copy()
            out["duran_arac"] = np.mean([x.duran_arac.values for x in parts], axis=0)
            return out
    return None


def table_shocks(df):
    """Şok tablosu: zirve kuyruk, bozulma yüzdesi, toparlanma süresi."""
    s0 = df[df.senaryo == "S0_normal"]
    rows = []
    full = load_summary(per_train_seed=True)
    for sc in ["S1_yogunluk", "S2_tek_kol"] + config.TEST_SCENARIOS_SENSOR:
        d = df[df.senaryo == sc]
        if d.empty:
            continue
        for m, r in method_order(d):
            kopya = bool(d[(d.yontem == m) & (d.odul == r)].kopya_S0.any())
            g = d[(d.yontem == m) & (d.odul == r)].set_index("tohum")
            n = s0[(s0.yontem == m) & (s0.odul == r)].set_index("tohum")
            common = g.index.intersection(n.index)
            bozulma = 100 * (g.loc[common, "ort_toplam_bekleme_sn"] - n.loc[common, "ort_toplam_bekleme_sn"]) \
                / n.loc[common, "ort_toplam_bekleme_sn"]
            rec = []
            runs = full[(full.senaryo == sc) & (full.yontem == m) & (full.odul == r)]
            for _, x in runs.iterrows():  # RL'de her (test tohumu, eğitim tohumu) koşusu ayrı
                a = read_ts(sc, m, r, x.tohum, x.egitim_tohumu)
                b = read_ts("S0_normal", m, r, x.tohum, x.egitim_tohumu)
                if a is not None and b is not None and not kopya:
                    rec.append(recovery_time(a, b))
            rec = np.array(rec)
            n_fail = int(np.isnan(rec).sum())
            if kopya:
                rec_txt = "— (sensör kullanmaz, S0 kopyası)"
            elif not len(rec):
                rec_txt = "—"
            elif n_fail == len(rec):
                rec_txt = f"{L('toparlanmadi')} ({n_fail}/{len(rec)} sansürlü)"
            else:
                rec_txt = fmt(np.nanmean(rec), ci95(rec), 0) + (f" ({n_fail}/{len(rec)} sansürlü)" if n_fail else "")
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
             "aynı yöntem ve tohum, ort. toplam bekleme; toparlanma: duran araç 60 sn kayan ortalaması aynı tohumun "
             "S0 ortalamasının %110'u altında 60 sn kalana dek geçen süre, sağlanmazsa sansürlü (ortalamaya girmez)")


# ----------------------------------------------------------------------------
def table_fairness(df):
    """Adalet tablosu: kol başına bekleme ve en uzun kırmızı."""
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
    """Eğitim süresi tablosu (GA yakınsama kaydı, RL eğitim durumu dosyaları)."""
    rows = []
    ga = config.MODELS_DIR / "ga_best.json"
    if ga.exists():
        d = json.loads(ga.read_text(encoding="utf-8"))
        # ga_best.json'daki sure_dk yalnızca son başlatmadan sonrasını sayar (--resume ile devam edildiyse eksik).
        # Nesil süreleri checkpoint'le korunduğu için toplam süre yakınsama kaydından alınır.
        conv = config.RESULTS_DIR / "ga_yakinsama.csv"
        sure = round(pd.read_csv(conv).sure_sn.sum() / 60, 1) if conv.exists() else d["sure_dk"]
        rows.append({L("yontem"): L("genetik_algoritma"), L("egitim_suresi_dk"): sure,
                     "Simülasyon": d["farkli_birey_sayisi"] * len(d["uygunluk_tohumlari"])})
    for p in sorted(config.MODELS_DIR.glob("*_egitim_durumu.json")):
        if "_duman" in p.stem:
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        m = "q_learning" if d["algo"] == "qlearning" else "dqn"
        if d.get("talep", "normal") != "normal":
            m += "_" + d["talep"]
        ev = config.RESULTS_DIR / "learning" / (p.stem.replace("_egitim_durumu", "") + "_deger.csv")
        n_eval = len(pd.read_csv(ev)) if ev.exists() else 0
        rows.append({L("yontem"): method_label(m, d["odul"]) + f", tohum {d.get('egitim_tohumu', '-')}",
                     L("egitim_suresi_dk"): d["sure_dk"], "Simülasyon": d["bolum"] + n_eval})
    gy = config.MODELS_DIR / "ga_yogun_best.json"
    if gy.exists():
        d = json.loads(gy.read_text(encoding="utf-8"))
        conv = config.RESULTS_DIR / "ga_yogun_yakinsama.csv"
        rows.insert(1, {L("yontem"): L("genetik_algoritma_yogun"),
                        L("egitim_suresi_dk"): round(pd.read_csv(conv).sure_sn.sum() / 60, 1) if conv.exists() else d["sure_dk"],
                        "Simülasyon": d["farkli_birey_sayisi"] * len(d["uygunluk_tohumlari"])})
    if rows:
        save(pd.DataFrame(rows), "tablo_egitim_suresi",
             "Eğitim süresi (duvar saati, dk). GA: nesil sürelerinin toplamı, her nesilde bireyler 10 süreçle paralel. "
             "RL: model başına, modeller 10 süreçle aynı anda koştu (her model tek süreç). "
             "Simülasyon: GA = farklı birey × uygunluk tohumu; RL = eğitim bölümü + açgözlü değerlendirme")


# ----------------------------------------------------------------------------
SENSOR_METHODS = ["kural_tabanli", "q_learning", "dqn"]


def sensor_levels():
    """[(etiket, senaryo)]: k = 0 (S0 normal), S3 k düzeyleri, kol karartması."""
    return [("0", "S0_normal")] + [(str(k), f"S3_k{k}") for k in config.S3_K_LEVELS] + [("kol", "S3_kol")]


def table_sensor(df):
    rows = []
    for m, r in method_order(df[df.senaryo == "S0_normal"]):
        row = {L("yontem"): method_label(m, r)}
        for lab, sc in sensor_levels():
            g = df[(df.senaryo == sc) & (df.yontem == m) & (df.odul == r)].ort_toplam_bekleme_sn
            row[f"k={lab}"] = fmt(g.mean(), ci95(g)) if len(g) else "—"
        rows.append(row)
    save(pd.DataFrame(rows), "tablo_sensor",
         "S3 sensör arızası, ort. toplam bekleme (sn), ortalama ± %95 GA, test tohumları 101–110; k = bozuk şerit "
         "sayısı (şeritler her test tohumunda o tohumdan rastgele seçilir), k=0 = S0 normal, kol = bir kolun bütün "
         "şeritleri; sabit/Webster/GA sensör kullanmaz (S0 kopyası); Q-Learning/DQN = 5 eğitim tohumu ortalaması")


def table_breakpoint(df):
    """Her sensörlü yöntem için, her k'da GA ve Webster ile eşleştirilmiş Wilcoxon (test tohumu üzerinden).
    Holm düzeltmesi: her (yöntem, baz) çifti için 7 k düzeyi bir aile. Bütün (yöntem, k) çiftlerini tek aile
    yapmak (49 test) işe yaramaz: 10 tohumda tam Wilcoxon'un en küçük p'si 0,002, ×49 = 0,098 > 0,05, yani
    hiçbir fark anlamlı çıkamaz. Soru da yöntem başınadır ("bu yöntem hangi k'da GA'yı geçer")."""
    keys = [(m, r) for m, r in method_order(df[df.senaryo == "S0_normal"]) if m in SENSOR_METHODS]
    levels = [(lab, sc) for lab, sc in sensor_levels() if lab != "kol"]
    out = {key: {L("yontem"): method_label(*key)} for key in keys}
    for b in ["genetik_algoritma", "webster"]:
        tests = []  # (key, k, fark ortalaması, p)
        for key in keys:
            for lab, sc in levels:
                g = df[(df.senaryo == sc) & (df.yontem == key[0]) & (df.odul == key[1])].set_index("tohum")
                base = df[(df.senaryo == sc) & (df.yontem == b)].set_index("tohum")
                common = g.index.intersection(base.index)
                if len(common) == 0:
                    continue
                d = g.loc[common, "ort_toplam_bekleme_sn"] - base.loc[common, "ort_toplam_bekleme_sn"]
                tests.append((key, int(lab), d.mean(), wilcoxon_exact(d.values)))
        for key in keys:
            own = [t for t in tests if t[0] == key]
            mine = [(k, dm, pa) for (_, k, dm, _), pa in zip(own, holm([t[3] for t in own]))]
            worse = [k for k, dm, pa in mine if dm > 0 and pa < 0.05]
            better = [k for k, dm, pa in mine if dm < 0 and pa < 0.05]
            durum = " ".join(f"{k}:{'+' if (dm > 0 and pa < 0.05) else ('−' if (dm < 0 and pa < 0.05) else '=')}"
                             for k, dm, pa in mine)
            out[key][f"{L(b)}'dan kötü olduğu ilk k"] = str(min(worse)) if worse else "yok"
            out[key][f"{L(b)}'dan iyi olduğu son k"] = str(max(better)) if better else "yok"
            out[key][f"{L(b)}: k başına"] = durum
    save(pd.DataFrame(list(out.values())), "tablo_sensor_kirilma",
         "Sensörlü yöntemler × bozuk şerit sayısı k; eşleştirilmiş tam Wilcoxon (test tohumu, n=10, RL = 5 eğitim "
         "tohumu ortalaması), Holm düzeltmesi her yöntem ve baz için 7 k düzeyine (k=0..8); anlamlılık p<0,05. "
         "k başına: '−' bazdan anlamlı iyi, '+' anlamlı kötü, '=' fark yok. 10 tohumda tam Wilcoxon'un en küçük "
         "p'si 0,002 (Holm sonrası en küçük 0,014): ancak 10 tohumun hepsi aynı yönde ise anlamlı çıkar. "
         "ANALİZ DEĞİŞİKLİĞİ (sonuç görüldükten sonra yapıldı, 2026-12-13): ilk sürümde Holm ailesi her baz için "
         "bütün (yöntem, k) çiftleriydi (49 test); en küçük düzeltilmiş p 0,002 × 49 = 0,098 olduğundan hiçbir fark "
         "anlamlı çıkamıyordu. Aile yöntem başına 7 k düzeyine indirildi. Gerekçe: notes/analiz_degisiklikleri.md")


def table_reward_shock():
    """Ödül × şok: önce her eğitim tohumu için test tohumu ortalaması, sonra eğitim tohumları arası ort. ± std."""
    d = load_summary(per_train_seed=True)
    d = d[d.yontem.isin(["q_learning", "dqn"])]
    scen = [("S0_normal", "S0"), ("S1_yogunluk", "S1"), ("S2_tek_kol", "S2"), ("S3_k4", "S3 (k=4)")]
    rows = []
    for (m, r), g in d.groupby(["yontem", "odul"]):
        row = {L("yontem"): L(m), "Ödül": L(r)}
        for sc, lab in scen:
            per = g[g.senaryo == sc].groupby("egitim_tohumu").ort_toplam_bekleme_sn.mean()
            row[lab] = f"{per.mean():.1f} ± {per.std(ddof=1):.1f} [{per.min():.1f}–{per.max():.1f}]" if len(per) else "—"
        rows.append(row)
    save(pd.DataFrame(rows), "tablo_odul_sok",
         "Ödül × şok, ort. toplam bekleme (sn): eğitim tohumları (n=5) arası ortalama ± std [en küçük–en büyük]; "
         "her eğitim tohumunun değeri 10 test tohumunun ortalaması")


def table_demand(df):
    """Talep seviyesi tablosu (az / normal / yoğun, yoğunda eğitilmiş satırlar dahil)."""
    levels = [("S0_az", "az"), ("S0_normal", "normal"), ("S0_yogun", "yogun")]
    rows = []
    for m, r in method_order(df[df.senaryo == "S0_normal"]):
        row = {L("yontem"): method_label(m, r)}
        for sc, lab in levels:
            g = df[(df.senaryo == sc) & (df.yontem == m) & (df.odul == r)]
            row[L(lab)] = fmt(g.ort_toplam_bekleme_sn.mean(), ci95(g.ort_toplam_bekleme_sn)) if len(g) else "—"
            if lab == "yogun" and len(g):
                row["Yoğun: giremeyen araç"] = fmt(g.giremeyen_arac.mean(), ci95(g.giremeyen_arac), 0)
        rows.append(row)
    for m in ["webster_yogun", "genetik_algoritma_yogun", "dqn_yogun"]:
        for r in sorted(df[(df.senaryo == "S0_yogun") & (df.yontem == m)].odul.unique()):
            g = df[(df.senaryo == "S0_yogun") & (df.yontem == m) & (df.odul == r)]
            rows.append({L("yontem"): method_label(m, r), L("az"): "—", L("normal"): "—",
                         L("yogun"): fmt(g.ort_toplam_bekleme_sn.mean(), ci95(g.ort_toplam_bekleme_sn)),
                         "Yoğun: giremeyen araç": fmt(g.giremeyen_arac.mean(), ci95(g.giremeyen_arac), 0)})
    save(pd.DataFrame(rows), "tablo_talep",
         "Talep seviyesine göre ort. toplam bekleme (sn), ortalama ± %95 GA, test tohumları 101–110; bütün öğrenen "
         "yöntemler, GA ve Webster normal talepte (0,40) eğitildi/hesaplandı, az ve yoğun talepte değiştirilmeden kullanıldı. "
         "'yoğunda eğitildi/hesaplandı' satırları (ek deney): GA (20 × 30, uygunluk tohumları 1–3), DQN (3 ödül × "
         "eğitim tohumu 1–3, 100 bölüm, ödül ölçeği yoğunda kalibre) ve Webster yoğun talepte (1,00) "
         "eğitildi/hesaplandı, yalnızca yoğun talepte test edildi; DQN = 3 eğitim tohumu ortalaması")


# ----------------------------------------------------------------------------
# Eğitim tohumu düzeyinde analiz: her eğitim tohumunun (bağımsız model) değeri = 10 test tohumunun ortalaması.
# Aynı modelin 10 test koşusu bağımsız sayılmaz; birim = model (n = 5).
REWARD_SCEN = [("S0_normal", "S0"), ("S1_yogunluk", "S1"), ("S2_tek_kol", "S2"), ("S3_k4", "S3 (k=4)")]


def per_model(d, m, r, sc):
    """Bir (yöntem, ödül, senaryo) için eğitim tohumu başına test tohumu ortalaması (Series, indeks eğitim tohumu)."""
    g = d[(d.yontem == m) & (d.odul == r) & (d.senaryo == sc)]
    return g.groupby("egitim_tohumu").ort_toplam_bekleme_sn.mean()


def table_ql_median():
    """Q-Learning medyan ve [en küçük–en büyük] tablosu (eğitim tohumu düzeyi)."""
    d = load_summary(per_train_seed=True)
    rows = []
    for r in config.RL_REWARDS:
        row = {L("yontem"): method_label("q_learning", r)}
        for sc, lab in REWARD_SCEN:
            v = per_model(d, "q_learning", r, sc)
            row[lab] = f"{v.median():.1f} [{v.min():.1f}–{v.max():.1f}]" if len(v) else "—"
        row["Eğitim tohumu başına S0"] = " / ".join(f"{x:.1f}" for x in per_model(d, "q_learning", r, "S0_normal").values)
        rows.append(row)
    save(pd.DataFrame(rows), "tablo_ql_medyan",
         "Q-Learning, ort. toplam bekleme (sn): 5 eğitim tohumunun medyanı [en küçük–en büyük]; her eğitim tohumunun "
         "değeri 10 test tohumunun (101–110) ortalaması. Ortalama yerine medyan: tohumlar arası dağılım çarpık "
         "(tek bir kötü tohum ortalamayı çekiyor)")


def table_dqn_pressure_s1():
    """DQN + basınç, S1: eğitim tohumu başına S0/S1 bekleme, bozulma ve toparlanma durumu."""
    d = load_summary(per_train_seed=True)
    rows = []
    for e in sorted(d[(d.yontem == "dqn") & (d.odul == "basinc")].egitim_tohumu.unique()):
        g1 = d[(d.yontem == "dqn") & (d.odul == "basinc") & (d.egitim_tohumu == e) & (d.senaryo == "S1_yogunluk")]
        g0 = d[(d.yontem == "dqn") & (d.odul == "basinc") & (d.egitim_tohumu == e) & (d.senaryo == "S0_normal")]
        g1, g0 = g1.set_index("tohum"), g0.set_index("tohum")
        common = g1.index.intersection(g0.index)
        boz = 100 * (g1.loc[common].ort_toplam_bekleme_sn - g0.loc[common].ort_toplam_bekleme_sn) / \
            g0.loc[common].ort_toplam_bekleme_sn
        rec = []
        for t in common:
            a, b = read_ts("S1_yogunluk", "dqn", "basinc", t, e), read_ts("S0_normal", "dqn", "basinc", t, e)
            if a is not None and b is not None:
                rec.append(recovery_time(a, b))
        rec = np.array(rec)
        ok = rec[~np.isnan(rec)]
        rows.append({"Eğitim tohumu": e,
                     "S0 bekleme (sn)": fmt(g0.ort_toplam_bekleme_sn.mean(), ci95(g0.ort_toplam_bekleme_sn)),
                     "S1 bekleme (sn)": fmt(g1.ort_toplam_bekleme_sn.mean(), ci95(g1.ort_toplam_bekleme_sn)),
                     "S1 giremeyen araç": fmt(g1.giremeyen_arac.mean(), ci95(g1.giremeyen_arac), 0),
                     L("bozulma_yuzde"): fmt(boz.mean(), ci95(boz)),
                     "Toparlanan test tohumu": f"{len(ok)}/{len(rec)}",
                     "Toparlanma süresi (sn, toparlananlar)": (fmt(ok.mean(), ci95(ok), 0) if len(ok) > 1
                                                                 else f"{ok[0]:.0f} (tek tohum)" if len(ok) else "—")})
    save(pd.DataFrame(rows), "tablo_dqn_basinc_s1",
         "DQN + basınç ödülü, S1 (tüm kollar ×2, 1200–1500 sn), eğitim tohumu başına; test tohumları 101–110, "
         "ortalama ± %95 GA; toparlanma tanımı tablo_soklar ile aynı")


def table_reward_seed_level():
    """Ödül karşılaştırması, birim = eğitim tohumu (n=5). Test: tam Mann–Whitney (bağımsız modeller; ödüller arası
    eğitim tohumu eşleşmesi anlamsız), her (algoritma, senaryo) içinde 3 ödül çifti için Holm."""
    d = load_summary(per_train_seed=True)
    rows, tests = [], []
    for m in ["q_learning", "dqn"]:
        for sc, lab in REWARD_SCEN:
            vals = {r: per_model(d, m, r, sc) for r in config.RL_REWARDS}
            for r in config.RL_REWARDS:
                v = vals[r]
                rows.append({L("yontem"): L(m), "Senaryo": lab, "Ödül": L(r), "n": len(v),
                             "Ortalama [en küçük–en büyük]": f"{v.mean():.1f} [{v.min():.1f}–{v.max():.1f}]",
                             "Medyan": f"{v.median():.1f}"})
            pairs = [(a, b) for i, a in enumerate(config.RL_REWARDS) for b in config.RL_REWARDS[i + 1:]]
            ps = [mannwhitney_exact(vals[a].values, vals[b].values) for a, b in pairs]
            for (a, b), pr, pa in zip(pairs, ps, holm(ps)):
                da = vals[a].median() - vals[b].median()
                tests.append({L("yontem"): L(m), "Senaryo": lab, "Karşılaştırma": f"{L(a)} – {L(b)}",
                              "Medyan farkı (sn)": f"{da:+.1f}", "p (ham)": round(pr, 3), "p (Holm)": round(pa, 3),
                              "Anlamlı (p<0,05)": "evet" if pa < 0.05 else "hayır"})
    save(pd.DataFrame(rows), "tablo_odul_tohum",
         "Ödül × senaryo, birim = eğitim tohumu (n=5 bağımsız model), değer = 10 test tohumunun ortalaması; ort. "
         "toplam bekleme (sn)")
    save(pd.DataFrame(tests), "tablo_odul_testleri",
         "Ödül çiftleri, birim = eğitim tohumu (n=5 / n=5), tam iki yönlü Mann–Whitney (modeller bağımsız; aynı "
         "modelin 10 test koşusu ayrı gözlem sayılmaz). Holm: her algoritma × senaryo içinde 3 çift. 5'e 5'te en "
         "küçük ham p = 2/252 = 0,008, Holm sonrası en küçük 0,024: ancak iki grup tamamen ayrışırsa anlamlı çıkar")


if __name__ == "__main__":
    df = load_summary()
    table_s0(df)
    table_shocks(df)
    table_train_seeds()
    table_sensor(df)
    table_breakpoint(df)
    table_reward_shock()
    table_demand(df)
    table_ql_median()
    table_dqn_pressure_s1()
    table_reward_seed_level()
    table_fairness(df)
    table_training_time()

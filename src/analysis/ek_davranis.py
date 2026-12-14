"""Ek analiz 2–4 (sonuçlar görüldükten sonra, 2026-12-14): izleme koşularından politika davranışı.

Girdi: results/tani/izler/*.csv ve results/tani/satirlar.csv (src/tani_izleme.py üretir; summary_all'a yazılmaz).
Çıktı:
  paper/tables/tablo_dqn_basinc_tani.csv     madde 2: DQN basınç, S1 (ve aynı modellerin S0'ı, karşılaştırma)
  paper/tables/tablo_sensor_k8_davranis.csv  madde 3: S3 k=8 ile S0, şok aralığı 1200–1500 sn
  paper/tables/tablo_politika.csv            madde 4: S0 normal politika özeti
Tanımlar:
  "seçilen eylem" = yöntemin istediği yeşil faz (sumo-rl en kısa yeşil dolmadan gelen değişim isteğini uygulamaz).
  "yeşil süresi"  = ışık durumu (saniyelik) aynı yeşil fazda kesintisiz kaldığı süre; sarı ayırır.
  "faz değişimi"  = bir yeşil dönemin bitip başka bir yeşil fazın başlaması.
  "zorunlu"       = en uzun yeşil (60 sn) sınırı yüzünden seçilen eylemin sonraki faza çevrildiği adım.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

IZ = config.RESULTS_DIR / "tani" / "izler"
TAB = config.TABLES_DIR
FAZ = ["K-G düz", "K-G sol", "D-B düz", "D-B sol"]  # faz 0..3 (CLAUDE.md, net.xml'den)
SOK = (config.SHOCK_START, config.SHOCK_END)


def runs():
    out = []
    for p in sorted(IZ.glob("*__adim.csv")):
        sc, m, r, e, s, _ = p.stem.split("__")
        out.append({"senaryo": sc, "yontem": m, "odul": r, "egitim_tohumu": e[1:], "tohum": int(s),
                    "adim": p, "saniye": p.with_name(p.name.replace("__adim", "__saniye"))})
    return pd.DataFrame(out)


def segments(sec: pd.DataFrame):
    """Saniyelik yeşil faz dizisinden yeşil dönemler: (faz, başlangıç t, süre)."""
    f = sec.yesil_faz.to_numpy()
    t = sec.t.to_numpy()
    seg, i = [], 0
    while i < len(f):
        j = i
        while j + 1 < len(f) and f[j + 1] == f[i]:
            j += 1
        if f[i] >= 0:
            seg.append((int(f[i]), t[i], j - i + 1))
        i = j + 1
    return pd.DataFrame(seg, columns=["faz", "t0", "sure"])


def run_stats(row, t_lo=0, t_hi=config.NUM_SECONDS):
    """Bir koşunun (t_lo, t_hi] aralığındaki davranışı."""
    a = pd.read_csv(row.adim)
    s = pd.read_csv(row.saniye)
    a = a[(a.t > t_lo) & (a.t <= t_hi)]
    s_w = s[(s.t > t_lo) & (s.t <= t_hi)]
    seg = segments(s)
    seg_w = seg[(seg.t0 > t_lo) & (seg.t0 <= t_hi)]
    d = {}
    for k in range(4):
        d[f"secilen_pay_{k}"] = (a.secilen == k).mean()
        d[f"yesil_pay_{k}"] = (s_w.yesil_faz == k).sum() / max(1, (s_w.yesil_faz >= 0).sum())
        g = seg_w[seg_w.faz == k].sure
        d[f"ort_yesil_{k}"] = g.mean() if len(g) else np.nan
    d["faz_degisimi"] = len(seg_w)  # aralıkta başlayan yeşil dönem sayısı
    d["zorunlu"] = int((a.secilen != a.uygulanan).sum())
    d["kuyruk_zirve"] = a.duran_arac.max()
    d["kuyruk_ort"] = a.duran_arac.mean()
    # seçilen eylemin, o anki faza göre en sık değeri (gözlem sıfırken politika neye dönüşüyor)
    d["faz_secim_eslemesi"] = " ".join(
        f"{k}→{int(g.secilen.mode().iloc[0])}" for k, g in a.groupby("onceki_faz")) if len(a) else ""
    return d


def model_mean(rows, **kw):
    """Aynı modelin 10 test tohumunun ortalaması (sayısal), eşleme için en sık görülen."""
    st = pd.DataFrame([run_stats(r, **kw) for r in rows.itertuples()])
    m = st.drop(columns="faz_secim_eslemesi").mean().astype(object)
    m["faz_secim_eslemesi"] = st.faz_secim_eslemesi.mode().iloc[0]
    m["eslemesi_ayni_tohum"] = int((st.faz_secim_eslemesi == m["faz_secim_eslemesi"]).sum())
    return m


def pct(x):
    return round(100 * x, 1)


def main():
    """İzleme koşularından üç ek tabloyu (tanı, sensör k=8, politika) üretir."""
    R = runs()
    sat = pd.read_csv(config.RESULTS_DIR / "tani" / "satirlar.csv")
    sat["egitim_tohumu"] = sat.egitim_tohumu.astype(str)
    summ = pd.read_csv(config.RESULTS_DIR / "summary_all.csv")
    summ["egitim_tohumu"] = summ.egitim_tohumu.astype(str)
    summ["odul"] = summ.odul.fillna("-")
    sat["odul"] = sat.odul.fillna("-")

    # Tutarlılık: izleme koşuları summary_all'daki test koşularıyla aynı sonucu vermeli
    k = ["senaryo", "yontem", "odul", "egitim_tohumu", "tohum"]
    j = sat.merge(summ[summ.senaryo.isin(sat.senaryo.unique())][k + ["ort_toplam_bekleme_sn", "zorunlu_faz_degisimi"]],
                  on=k, suffixes=("", "_ozet"))
    fark = (j.ort_toplam_bekleme_sn - j.ort_toplam_bekleme_sn_ozet).abs().max()
    print(f"tutarlılık: {len(j)}/{len(sat)} koşu eşleşti, en büyük bekleme farkı {fark:.2e} sn, "
          f"zorunlu farkı {(j.zorunlu_faz_degisimi - j.zorunlu_faz_degisimi_ozet).abs().max()}")

    def satir(sc, m, r, e):
        return sat[(sat.senaryo == sc) & (sat.yontem == m) & (sat.odul == r) & (sat.egitim_tohumu == e)]

    # ---------------- Madde 2: DQN basınç S1 tanısı ----------------
    rows = []
    for e in ["1", "2", "3", "4", "5"]:
        for sc in ["S1_yogunluk", "S0_normal"]:
            rr = R[(R.senaryo == sc) & (R.yontem == "dqn") & (R.odul == "basinc") & (R.egitim_tohumu == e)]
            tum = model_mean(rr)
            sok = model_mean(rr, t_lo=SOK[0], t_hi=SOK[1])
            son = model_mean(rr, t_lo=SOK[1], t_hi=config.NUM_SECONDS)
            ss = satir(sc, "dqn", "basinc", e)
            agir = int(np.argmax([son[f"yesil_pay_{q}"] for q in range(4)]))
            rows.append({
                "egitim_tohumu": int(e), "grup": "çöken" if e in ("2", "4") else "sağlam", "senaryo": sc,
                "ort_toplam_bekleme_sn": ss.ort_toplam_bekleme_sn.mean(),
                "giremeyen_arac": ss.giremeyen_arac.mean(),
                **{f"kol_bekleme_sn_{k}": ss[f"kol_{k}_ort_toplam_bekleme_sn"].mean() for k in ["n_t", "s_t", "e_t", "w_t"]},
                **{f"max_kirmizi_sn_{k}": ss[f"kol_{k}_max_kirmizi_sn"].mean() for k in ["n_t", "s_t", "e_t", "w_t"]},
                **{f"secilen_%_{FAZ[q]}": pct(tum[f"secilen_pay_{q}"]) for q in range(4)},
                **{f"ort_yesil_sn_{FAZ[q]}": round(tum[f"ort_yesil_{q}"], 1) for q in range(4)},
                "zorunlu_faz_degisimi": ss.zorunlu_faz_degisimi.mean(),
                "zorunlu_sok_sonrasi": son["zorunlu"],
                "kuyruk_zirve_sok": sok["kuyruk_zirve"], "kuyruk_zirve_sok_sonrasi": son["kuyruk_zirve"],
                "kuyruk_ort_sok_sonrasi": round(son["kuyruk_ort"], 1),
                "sok_sonrasi_agir_faz": FAZ[agir],
                **{f"sok_sonrasi_yesil_%_{FAZ[q]}": pct(son[f"yesil_pay_{q}"]) for q in range(4)},
                "sok_sonrasi_ort_yesil_sn_" + FAZ[agir]: round(son[f"ort_yesil_{agir}"], 1),
            })
    t2 = pd.DataFrame(rows)
    t2.to_csv(TAB / "tablo_dqn_basinc_tani.csv", index=False, float_format="%.2f")

    # ---------------- Madde 3: S3 k=8 davranışı ----------------
    rows = []
    for m, r in [("dqn", "basinc"), ("dqn", "kuyruk"), ("dqn", "bekleme_farki"), ("kural_tabanli", "-")]:
        es = ["1", "2", "3", "4", "5"] if m == "dqn" else ["-"]
        for e in es:
            for sc in ["S3_k8", "S0_normal"]:
                rr = R[(R.senaryo == sc) & (R.yontem == m) & (R.odul == r) & (R.egitim_tohumu == e)]
                w = model_mean(rr, t_lo=SOK[0], t_hi=SOK[1])
                ss = satir(sc, m, r, e)
                rows.append({"yontem": m, "odul": r, "egitim_tohumu": e, "senaryo": sc,
                             "ort_toplam_bekleme_sn_tum_kosu": ss.ort_toplam_bekleme_sn.mean(),
                             **{f"secilen_%_{FAZ[q]}": pct(w[f"secilen_pay_{q}"]) for q in range(4)},
                             **{f"ort_yesil_sn_{FAZ[q]}": round(w[f"ort_yesil_{q}"], 1) for q in range(4)},
                             **{f"yesil_%_{FAZ[q]}": pct(w[f"yesil_pay_{q}"]) for q in range(4)},
                             "faz_degisimi_300sn": w["faz_degisimi"], "zorunlu_300sn": w["zorunlu"],
                             "faz_secim_eslemesi": w["faz_secim_eslemesi"],
                             "eslemesi_ayni_tohum": f"{int(w['eslemesi_ayni_tohum'])}/10"})
    t3 = pd.DataFrame(rows)
    # DQN için ödül başına 5 modelin ortalama satırı
    num = [c for c in t3.columns if c not in ("yontem", "odul", "egitim_tohumu", "senaryo", "faz_secim_eslemesi", "eslemesi_ayni_tohum")]
    t3[num] = t3[num].astype(float)
    ort = t3[t3.yontem == "dqn"].groupby(["yontem", "odul", "senaryo"], as_index=False)[num].mean()
    ort["egitim_tohumu"] = "ort (1–5)"
    t3 = pd.concat([t3, ort], ignore_index=True)
    t3.to_csv(TAB / "tablo_sensor_k8_davranis.csv", index=False, float_format="%.2f")

    # ---------------- Madde 4: politika özeti, S0 normal ----------------
    rows = []
    s0 = R[R.senaryo == "S0_normal"]
    for (m, r), g in s0.groupby(["yontem", "odul"]):
        per = []
        for e, ge in g.groupby("egitim_tohumu"):
            st = model_mean(ge)
            ss = satir("S0_normal", m, r, e)
            st["degisim_saat"] = st["faz_degisimi"] * 3600 / config.NUM_SECONDS  # saatte faz değişimi
            for kol in ["n_t", "s_t", "e_t", "w_t"]:
                st[f"max_kirmizi_{kol}"] = ss[f"kol_{kol}_max_kirmizi_sn"].mean()
            per.append(st.drop("faz_secim_eslemesi"))
        p = pd.DataFrame(per).astype(float).mean()  # RL: 5 eğitim tohumunun ortalaması
        rows.append({"yontem": m, "odul": r, "model_sayisi": len(per),
                     **{f"ort_yesil_sn_{FAZ[q]}": round(p[f"ort_yesil_{q}"], 1) for q in range(4)},
                     "faz_degisimi_saatte": round(p["degisim_saat"], 1),
                     **{f"yesil_payi_%_{FAZ[q]}": pct(p[f"yesil_pay_{q}"]) for q in range(4)},
                     **{f"max_kirmizi_sn_{k}": round(p[f"max_kirmizi_{k}"], 1) for k in ["n_t", "s_t", "e_t", "w_t"]}})
    t4 = pd.DataFrame(rows)
    t4.to_csv(TAB / "tablo_politika.csv", index=False)

    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(t2.T.to_string()); print(t3.to_string()); print(t4.to_string())


if __name__ == "__main__":
    sys.exit(main())

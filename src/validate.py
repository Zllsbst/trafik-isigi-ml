"""Şartname bölüm 10: 9 doğrulama testi + test 10 (en uzun yeşil <= config.MAX_GREEN, Seçenek A).

Yalnızca EĞİTİM tohumları kullanılır (test tohumları 101–110'a bakılmaz). Koşular save=False ile
yapılır (results/runs'a yazılmaz, summary_all.csv'yi kirletmez).
Çalıştırma: .\\.venv\\Scripts\\python.exe src\\validate.py
Çıktı: ekrana + results/kalibrasyon/dogrulama.txt
"""
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import datetime
from multiprocessing import Pool

import config
import numpy as np
import pandas as pd
from runner import TRIPINFO_DIR, _job, full_run_id

RESULTS = []
SEED = 1  # eğitim tohumu


def report(no, name, ok, detail):
    line = f"[{'GEÇTİ' if ok else 'KALDI'}] {no}. {name}: {detail}"
    RESULTS.append((no, ok, line))
    print(line, flush=True)


def ctrl(key, seed=0):
    """Doğrulama için kontrolcü kurar (ad -> kontrolcü)."""
    from agents.fixed_time import FixedTimeController
    from agents.random_policy import RandomController
    from agents.rule_based import RuleBasedController
    return {"sabit": FixedTimeController, "kural": RuleBasedController,
            "rastgele": lambda: RandomController(seed=seed)}[key]()


def job(key, **kw):
    kw.setdefault("save", False)
    return (ctrl(key), kw)


class Recorder:
    """Bir kontrolcüyü sarar, her adımın ödülünü kaydeder (öğrenme yapmaz)."""
    fixed_ts = False

    def __init__(self, key, seed=0):
        self.inner, self.name = ctrl(key, seed), ctrl(key, seed).name
        self.rewards = []

    def params(self):
        return self.inner.params()

    def reset(self, env):
        self.inner.reset(env)
        self.rewards = []

    def act(self, obs, env):
        return self.inner.act(obs, env)

    def learn(self, obs, action, reward, next_obs, terminal):
        self.rewards.append(reward)


def discounted_mean(rewards, gamma=0.95):
    """Her adımdan başlayan indirimli getirilerin ortalaması (ajanın büyüttüğü nicelik)."""
    g, out = 0.0, []
    for r in reversed(rewards):
        g = r + gamma * g
        out.append(g)
    return float(np.mean(out))


def action_part(rewards, gamma=0.95):
    """bekleme_farki için: G_t − W_{t−1}. W_t (birikmiş bekleme) ödüllerden geri kurulur: W_t = −Σ_{k≤t} r_k.
    G_t = W_{t−1} − (1−γ)·Σ_k γ^k W_{t+k}; ilk terim o anki durumdur, eylemden bağımsızdır (bütün eylemlerin
    Q değerine aynı sabit eklenir). Politikaları ayıran ikinci terimdir."""
    g, G = 0.0, []
    for r in reversed(rewards):
        g = r + gamma * g
        G.append(g)
    G = np.array(G[::-1])
    W = -np.cumsum(rewards)
    W_prev = np.concatenate([[0.0], W[:-1]])
    return float(np.mean(G - W_prev))


class Inatci:
    """Her zaman mevcut fazı korumak isteyen kontrolcü: en uzun yeşil sınırının zorlandığını test eder."""
    name, fixed_ts = "inatci", False

    def params(self):
        return {}

    def reset(self, env):
        pass

    def act(self, obs, env):
        return env.traffic_signals[env.ts_ids[0]].green_phase


def run_inatci():
    from runner import run_episode
    return run_episode(Inatci(), seed=SEED, save=False, tag="v")


def _rec_job(args):
    """Ödül kayıt koşusu (doğrulama test 3)."""
    from runner import run_episode
    key, kw = args
    c = Recorder(key)
    run_episode(c, **kw)
    return c.rewards


def trip_path(key, **kw):
    kw.setdefault("save", False)
    c = ctrl(key)
    return TRIPINFO_DIR / f"{full_run_id(c, kw['seed'], kw.get('scenario', 'S0_normal'), kw.get('reward', '-'), kw.get('tag'), False)}.xml"


if __name__ == "__main__":
    t0 = datetime.now()
    # Bütün simülasyonları tek seferde paralel koştur
    plan = {
        "det_sabit_a": job("sabit", seed=SEED, tag="det_a"), "det_sabit_b": job("sabit", seed=SEED, tag="det_b"),
        "det_kural_a": job("kural", seed=SEED, tag="det_a"), "det_kural_b": job("kural", seed=SEED, tag="det_b"),
        "det_rast_a": job("rastgele", seed=SEED, tag="det_a"), "det_rast_b": job("rastgele", seed=SEED, tag="det_b"),
        "s0_sabit": job("sabit", seed=SEED, tag="v"), "s1_sabit": job("sabit", seed=SEED, scenario="S1_yogunluk", tag="v"),
        "s2_sabit": job("sabit", seed=SEED, scenario="S2_tek_kol", tag="v"),
        "s3_sabit": job("sabit", seed=SEED, scenario="S3_k8", tag="v"),
        "s3_kural": job("kural", seed=SEED, scenario="S3_k8", tag="v"),
    }
    for s in (1, 2, 3):
        plan[f"kural_{s}"] = job("kural", seed=s, tag="v")
        plan[f"rast_{s}"] = job("rastgele", seed=s, tag="v")
    for r in config.RL_REWARDS:
        for s in (1, 2):
            plan[f"odul_kural_{r}_{s}"] = job("kural", seed=s, reward=r, tag="v")
            plan[f"odul_rast_{r}_{s}"] = job("rastgele", seed=s, reward=r, tag="v")
    keys = list(plan)
    rec_plan = {(k, r, s): (k, {"seed": s, "reward": r, "save": False, "tag": "isaret"})
                for k in ("kural", "rastgele") for r in config.RL_REWARDS for s in (1, 2)}
    with Pool(config.N_PROCESSES) as pool:
        rows = dict(zip(keys, pool.map(_job, [plan[k] for k in keys], chunksize=1)))
        recs = dict(zip(rec_plan, pool.map(_rec_job, list(rec_plan.values()), chunksize=1)))
    M = ["ort_toplam_bekleme_sn", "gecen_arac", "giremeyen_arac", "ort_duran_arac", "toplam_co2_mg", "toplam_odul"]

    # 1. Belirlenimcilik
    same = all(all(np.isclose(rows[f"det_{k}_a"][m], rows[f"det_{k}_b"][m], equal_nan=True) for m in M)
               for k in ("sabit", "kural", "rast"))
    report(1, "belirlenimcilik", same, "aynı tohum iki kez -> " + ", ".join(
        f"{k}: {rows[f'det_{k}_a']['ort_toplam_bekleme_sn']:.3f} / {rows[f'det_{k}_b']['ort_toplam_bekleme_sn']:.3f} sn"
        for k in ("sabit", "kural", "rast")))

    # 2. Rastgele politika kural tabanlıdan kötü
    kr = [rows[f"kural_{s}"]["ort_toplam_bekleme_sn"] for s in (1, 2, 3)]
    ra = [rows[f"rast_{s}"]["ort_toplam_bekleme_sn"] for s in (1, 2, 3)]
    report(2, "rastgele < kural tabanlı", all(a > b for a, b in zip(ra, kr)),
           f"tohum 1–3 toplam bekleme, rastgele {np.round(ra, 1).tolist()} vs kural {np.round(kr, 1).tolist()} sn")

    # 3. Ödül işaret testi: iyi politika (kural) her ödülde daha yüksek İNDİRİMLİ getiri (γ=0.95) almalı.
    # Not: bekleme_farki bir fark ödülü; bölüm toplamı kendini götürür (= −bitişteki anlık bekleme),
    # bu yüzden toplam ödül bu ödülde iyi/kötü politikayı ayırmaz. Ajan indirimli getiriyi büyütür.
    det = []
    ok3 = True
    for r in config.RL_REWARDS:
        f = action_part if r == "bekleme_farki" else discounted_mean
        a = [f(recs[("kural", r, s)]) for s in (1, 2)]
        b = [f(recs[("rastgele", r, s)]) for s in (1, 2)]
        if r == "bekleme_farki":
            raw = [discounted_mean(recs[(k, r, 1)]) for k in ("kural", "rastgele")]
            det.append(f"bekleme_farki ham indirimli getiri (tohum 1) kural {raw[0]:.2f}, rastgele {raw[1]:.2f} "
                       "(durum terimi W dahil, politikaları ayırmaz)")
        ta = [rows[f"odul_kural_{r}_{s}"]["toplam_odul"] for s in (1, 2)]
        tb = [rows[f"odul_rast_{r}_{s}"]["toplam_odul"] for s in (1, 2)]
        ok3 &= all(x > y for x, y in zip(a, b))
        det.append(f"{r}: {'eyleme bağlı getiri' if r == 'bekleme_farki' else 'indirimli getiri'} kural {np.round(a, 2).tolist()} > rastgele {np.round(b, 2).tolist()} "
                   f"(bölüm toplamı kural {np.round(ta, 0).tolist()}, rastgele {np.round(tb, 0).tolist()})")
    kuyruk_pos = max(max(recs[(k, "kuyruk", s)]) for k in ("kural", "rastgele") for s in (1, 2))
    ok3 &= kuyruk_pos <= 0
    det.append(f"kuyruk ödülü en büyük adım değeri {kuyruk_pos} (≤ 0 olmalı)")
    report(3, "ödül işaret testi", ok3, "; ".join(det))

    # 4. Tohum ayrıklığı
    checks = {
        "eğitim ∩ test = ∅": set(config.TRAIN_SEEDS).isdisjoint(config.TEST_SEEDS),
        "GA uygunluk ⊂ eğitim": set(config.GA_FIT_SEEDS) <= set(config.TRAIN_SEEDS),
        "RL değerlendirme ∈ eğitim": config.RL_EVAL_SEED in config.TRAIN_SEEDS,
    }
    for f, k in ((config.QL_BINS_FILE, "tohumlar"), (config.MODELS_DIR / "webster_normal.json", "olcum_tohumlari")):
        checks[f"{f.name} tohumları ⊂ eğitim"] = set(json.loads(f.read_text(encoding="utf-8"))[k]) <= set(config.TRAIN_SEEDS)
    import calibrate_demand
    import calibrate_obs
    checks["talep kalibrasyonu ⊂ eğitim"] = set(calibrate_demand.SEEDS) <= set(config.TRAIN_SEEDS)
    checks["gözlem kalibrasyonu ⊂ eğitim"] = set(calibrate_obs.SEEDS) <= set(config.TRAIN_SEEDS)
    report(4, "tohum ayrıklığı", all(checks.values()), ", ".join(f"{k}: {v}" for k, v in checks.items()))

    # 5. Q-Learning durum sayısı 500–2000, eşikler veriden
    from agents.qlearning import QLearningAgent
    bins = json.loads(config.QL_BINS_FILE.read_text(encoding="utf-8"))
    n_states = 4 * 2 * config.QL_N_LEVELS ** 4  # ObsLayout: 4 yeşil faz bu kavşakta
    ag = QLearningAgent()
    report(5, "Q-Learning durum sayısı", 500 <= n_states <= 2000 and ag.bins == bins["esikler"],
           f"{n_states} durum ({config.QL_N_LEVELS} seviye), eşikler {np.round(ag.bins, 4).tolist()} "
           f"kalibrasyon dosyasından ({bins['kural']}); kutu doluluğu {np.round(bins['kutu_dagilimi'], 3).tolist()}")

    # 6. GA: en iyi uygunluk artmaz; başlangıç popülasyonunda sabit ve Webster var (yapay uygunlukla, hızlı)
    from agents.ga import GeneticAlgorithm, read_green_durations
    orig = read_green_durations(config.NET_FILE, config.TS_ID)
    web = json.loads((config.MODELS_DIR / "webster_normal.json").read_text(encoding="utf-8"))["yesil_sureler_sn"]
    ga = GeneticAlgorithm(n_genes=4, pop_size=8, generations=6, seed=0, initial=[orig, web],
                          mutation_rate=config.GA_MUTATION_RATE)
    first_pop = []

    def fake_fit(inds):
        if not first_pop:
            first_pop.extend([list(map(int, i)) for i in inds])
        return [float(np.sum((np.array(i) - np.array([20, 8, 10, 7])) ** 2)) for i in inds]
    ga.run(fake_fit, log=lambda *_: None)
    bests = [h["en_iyi"] for h in ga.history]
    mono = all(b2 <= b1 + 1e-9 for b1, b2 in zip(bests, bests[1:]))
    has = orig in first_pop and web in first_pop
    report(6, "GA tekdüze + başlangıçta sabit/Webster", mono and has and ga.mutation_rate == 0.2,
           f"en iyi uygunluk nesillere göre {np.round(bests, 1).tolist()}; ilk popülasyonda sabit {orig}: "
           f"{orig in first_pop}, Webster {web}: {web in first_pop}; mutasyon {ga.mutation_rate}")

    # 7. Ölçüt tutarlılığı: koşucunun ölçütünü tripinfo XML'den bağımsız yeniden hesapla
    tp = trip_path("sabit", seed=SEED, tag="v")
    tr = ET.parse(tp).getroot().findall("tripinfo")
    tot = np.mean([float(t.get("waitingTime", 0)) + float(t.get("departDelay", 0)) for t in tr])
    r0 = rows["s0_sabit"]
    n_ok = len(tr) == r0["gecen_arac"] + r0["bitmeyen_arac"] + r0["giremeyen_arac"]
    report(7, "ölçüt tutarlılığı", np.isclose(tot, r0["ort_toplam_bekleme_sn"]) and n_ok,
           f"XML'den {tot:.3f} sn vs koşucu {r0['ort_toplam_bekleme_sn']:.3f} sn; araç sayısı {len(tr)} = "
           f"{r0['gecen_arac']}+{r0['bitmeyen_arac']}+{r0['giremeyen_arac']}")

    # 8. Şoklar uygulanıyor
    def arrivals(path, lo, hi, arm=None):
        n = 0
        for t in ET.parse(path).getroot().findall("tripinfo"):
            dep, dd = float(t.get("depart", -1)), float(t.get("departDelay", 0))
            want = dep - dd if dep >= 0 else None
            if want is None:  # giremeyen: istenen kalkış XML'de yok, kimlikten akım adı -> şok aralığında sayılmaz
                continue
            if lo <= want < hi and (arm is None or t.get("departLane", "").startswith(arm)):
                n += 1
        return n
    lo, hi = config.SHOCK_START, config.SHOCK_END
    a0 = arrivals(trip_path("sabit", seed=SEED, tag="v"), lo, hi)
    a1 = arrivals(trip_path("sabit", seed=SEED, scenario="S1_yogunluk", tag="v"), lo, hi)
    e0 = arrivals(trip_path("sabit", seed=SEED, tag="v"), lo, hi, "e_t")
    e2 = arrivals(trip_path("sabit", seed=SEED, scenario="S2_tek_kol", tag="v"), lo, hi, "e_t")
    from scenarios import SensorFault

    class _TS:  # SensorFault yalnızca şerit listesi ve faz sayısını okur
        lanes = ["n_t_0", "n_t_1", "e_t_0", "e_t_1", "s_t_0", "s_t_1", "w_t_0", "w_t_1"]
        num_green_phases = 4

    class _Env:
        traffic_signals = {"t": _TS()}
        ts_ids = ["t"]
    from scenarios import fault_lanes
    sf = SensorFault(_Env(), fault_lanes("S3_k8", SEED, _TS.lanes))
    # tohuma bağlı şerit seçimi: aynı tohum aynı şeritler, tohumlar arası farklı, k düzeyleri iç içe
    sel = {s: fault_lanes("S3_k2", s, _TS.lanes) for s in config.TEST_SEEDS}
    same_seed = all(fault_lanes("S3_k2", s, _TS.lanes) == sel[s] for s in config.TEST_SEEDS)
    varies = len({tuple(v) for v in sel.values()}) > 1
    nested = all(set(fault_lanes("S3_k2", s, _TS.lanes)) <= set(fault_lanes("S3_k3", s, _TS.lanes))
                 for s in config.TEST_SEEDS)
    sizes = all(len(fault_lanes(f"S3_k{k}", s, _TS.lanes)) == k for k in config.S3_K_LEVELS for s in config.TEST_SEEDS)
    o = np.ones(21)
    zero_in = np.all(sf.apply(o, 1300)[5:] == 0) and np.all(sf.apply(o, 1300)[:5] == 1)
    untouched = np.all(sf.apply(o, 1100) == 1) and np.all(sf.apply(o, 1500) == 1)
    phys = all(np.isclose(rows["s3_sabit"][m], rows["s0_sabit"][m]) for m in M if m != "toplam_odul")
    acts = not np.isclose(rows["s3_kural"]["ort_toplam_bekleme_sn"], rows["kural_1"]["ort_toplam_bekleme_sn"])
    ok8 = (1.7 <= a1 / a0 <= 2.3 and 2.4 <= e2 / max(e0, 1) <= 3.6 and zero_in and untouched and phys and acts
           and same_seed and varies and nested and sizes)
    report(8, "şoklar uygulanıyor", ok8,
           f"S1 şok aralığı geliş {a1}/{a0} = {a1 / a0:.2f}x; S2 Doğu kolu {e2}/{e0} = {e2 / max(e0, 1):.2f}x; "
           f"S3 aralıkta sıfırlama {zero_in}, aralık dışı dokunulmamış {untouched}; sabit S3 = S0 (fizik aynı) {phys}; "
           f"kural S3 ≠ S0 (yöntem etkileniyor) {acts}; bozuk şeritler tohumdan: aynı tohum aynı {same_seed}, "
           f"tohumlar arası farklı {varies} ({len({tuple(v) for v in sel.values()})} farklı k=2 seçimi / 10 tohum), "
           f"iç içe {nested}, boyut = k {sizes} "
           f"({rows['s3_kural']['ort_toplam_bekleme_sn']:.2f} vs {rows['kural_1']['ort_toplam_bekleme_sn']:.2f} sn)")

    # 9. Duman testleri (ayrı süreçte: GA ve RL eğitim scriptleri)
    py = sys.executable
    outs = {}
    for name, cmd in {"GA": [py, "src/ga_train.py", "--smoke"],
                      "RL": [py, "src/train_rl.py", "--algo", "all", "--reward", "all", "--tohum", "0", "--smoke"]}.items():
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        outs[name] = (p.returncode, "BİTTİ" in p.stdout, p.stdout.count("HATA"))
    ok9 = all(rc == 0 and done and nerr == 0 for rc, done, nerr in outs.values())
    report(9, "duman testleri", ok9, ", ".join(f"{k}: çıkış kodu {rc}, bitti {d}, hata {e}"
                                               for k, (rc, d, e) in outs.items()))

    # 10. En uzun yeşil <= MAX_GREEN: (a) bu doğrulamanın bütün koşuları, (b) her zaman "fazı koru" diyen
    # inatçı bir kontrolcü (sınır zorlanmalı), (c) summary_all.csv varsa oradaki bütün koşular
    inat = run_inatci()
    own = max(r["max_yesil_sn"] for r in rows.values())
    ok10 = own <= config.MAX_GREEN and inat["max_yesil_sn"] <= config.MAX_GREEN and inat["zorunlu_faz_degisimi"] > 0
    det10 = (f"doğrulama koşularında en uzun yeşil {own} sn; inatçı kontrolcü {inat['max_yesil_sn']} sn "
             f"({inat['zorunlu_faz_degisimi']} zorunlu faz değişimi)")
    summ = config.RESULTS_DIR / "summary_all.csv"
    if summ.exists():
        d = pd.read_csv(summ)
        if "max_yesil_sn" in d:
            ok10 &= bool((d.max_yesil_sn <= config.MAX_GREEN).all())
            det10 += (f"; summary_all.csv: {len(d)} satırın en uzunu {d.max_yesil_sn.max()} sn, "
                      f"sınırı aşan {(d.max_yesil_sn > config.MAX_GREEN).sum()} satır; yöntem başına en uzun "
                      + ", ".join(f"{k} {v}" for k, v in d.groupby("yontem").max_yesil_sn.max().items()))
        else:
            ok10 = False
            det10 += "; summary_all.csv'de max_yesil_sn sütunu yok"
    report(10, f"en uzun yeşil <= {config.MAX_GREEN} sn", ok10, det10)

    n_ok = sum(ok for _, ok, _ in RESULTS)
    summary = f"\n{n_ok}/{len(RESULTS)} test geçti ({(datetime.now() - t0).seconds // 60} dk)"
    print(summary)
    out = config.RESULTS_DIR / "kalibrasyon" / "dogrulama.txt"
    out.write_text(f"{datetime.now():%Y-%m-%d %H:%M}\n" + "\n".join(l for *_, l in RESULTS) + summary + "\n",
                   encoding="utf-8")

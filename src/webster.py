"""Webster (1958) sabit programı (şartname bölüm 2.2).

Adımlar:
  1. Doygun akış s (araç/sn, şerit başına) ve faz başına kayıp süre simülasyondan ÖLÇÜLÜR:
     sabit programla, yoğun talepte (kuyruk hep dolu), yalnızca EĞİTİM tohumlarında.
     Yeşil başında kuyruğu en az MIN_QUEUE araç olan yeşiller "doygun" sayılır.
       s            = (yeşilin 3. sn'sinden sonra ve sarıda geçen araç) / (o süre)   [kalkış kaybı hariç]
       etkin yeşil  = (yeşil + sarıda geçen toplam araç) / s
       kayıp süre   = (yeşil + sarı) − etkin yeşil                               [faz başına]
  2. Akımlar q (araç/sn, şerit başına) rota dosyasından × talep ölçeği (test tohumu kullanılmaz).
  3. y_i = max(q_şerit / s_şerit), i. fazda yeşil alan şeritler üzerinden. Y = Σ y_i, L = Σ kayıp.
  4. C0 = (1.5 L + 5) / (1 − Y); Y ≥ 1 ise C0 = üst sınır (doygun, raporlanır).
  5. Etkin yeşil g_i = (C0 − L) · y_i / Y; gösterilen yeşil = g_i + (faz kaybı − sarı), [min, max] kırpılır.
Çalıştırma: .\\.venv\\Scripts\\python.exe src\\webster.py [--talep normal]
Çıktı: results/models/webster_<talep>.json
"""
from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from collections import defaultdict

import config
from agents.ga import is_green
from sumo_rl import SumoEnvironment

MIN_QUEUE = 6       # yeşil başında en az bu kadar duran araç varsa o yeşil doygun sayılır
STARTUP_SKIP = 3    # s ölçülürken yeşilin ilk 3 sn'si (kalkış kaybı) atlanır


def measure_saturation(seeds=tuple(config.WEBSTER_SAT_SEEDS), scale=1.0):
    """Şerit başına doygun akış (araç/sn) ve faz başına kayıp süre (sn) ölçer."""
    dep_mid, time_mid = defaultdict(float), defaultdict(float)   # s için
    dep_all, time_all = defaultdict(float), defaultdict(float)   # kayıp süre için
    n_seg = defaultdict(int)                                     # doygun yeşil sayısı
    for seed in seeds:
        env = SumoEnvironment(net_file=str(config.NET_FILE), route_file=str(config.ROUTE_FILE),
                              single_agent=True, use_gui=False, num_seconds=config.NUM_SECONDS,
                              fixed_ts=True, sumo_seed=seed, sumo_warnings=False,
                              additional_sumo_cmd=f"--no-step-log --scale {scale}")
        env.reset()
        conn, ts_id = env.sumo, env.ts_ids[0]
        links = conn.trafficlight.getControlledLinks(ts_id)
        link_lane = [l[0][0] if l else None for l in links]
        lanes = sorted({l for l in link_lane if l})
        prev_ids = {l: set(conn.lane.getLastStepVehicleIDs(l)) for l in lanes}
        # şerit başına o anki yeşil/sarı aralığın kaydı
        state_of = {l: "r" for l in lanes}
        seg = {l: None for l in lanes}  # {"sat": bool, "t": sn, "dep_mid":, "t_mid":, "dep":, "t_g":, "t_y":}
        for _ in range(config.NUM_SECONDS):
            conn.simulationStep()
            st = conn.trafficlight.getRedYellowGreenState(ts_id)
            for lane in lanes:
                cs = {st[i] for i, l in enumerate(link_lane) if l == lane}
                now = "G" if cs & {"G", "g"} else ("y" if "y" in cs else "r")
                ids = set(conn.lane.getLastStepVehicleIDs(lane))
                departed = len(prev_ids[lane] - ids)  # şeritten çıkıp kavşağa giren araç
                prev_ids[lane] = ids
                if now == "G" and state_of[lane] != "G":  # yeşil başladı
                    seg[lane] = {"sat": conn.lane.getLastStepHaltingNumber(lane) >= MIN_QUEUE,
                                 "t": 0, "dep_mid": 0, "t_mid": 0, "dep": 0, "t_g": 0, "t_y": 0}
                g = seg[lane]
                if g is not None and now in ("G", "y"):
                    g["t"] += 1
                    g["dep"] += departed
                    g["t_g" if now == "G" else "t_y"] += 1
                    if g["t"] > STARTUP_SKIP:
                        g["dep_mid"] += departed
                        g["t_mid"] += 1
                if g is not None and now == "r" and state_of[lane] != "r":  # sarı bitti, kaydet
                    if g["sat"]:
                        dep_mid[lane] += g["dep_mid"]
                        time_mid[lane] += g["t_mid"]
                        dep_all[lane] += g["dep"]
                        time_all[lane] += g["t_g"] + g["t_y"]
                        n_seg[lane] += 1
                    seg[lane] = None
                state_of[lane] = now
        env.close()
    # Ölçümler şerit tipine göre (şerit no: _0 sağ+düz, _1 sola) birleştirilir. Bu kavşakta 8 giriş
    # şeridi aynı geometride (hız 13.9 m/sn, uzunluk 141.95 m, net.xml'den kontrol edildi). Az yüklü
    # Doğu/Batı şeritleri hiç doygun olmadığından kendi ölçümleri yok; eşdeğer şeridin değerini alırlar.
    by_idx = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0])
    for l in time_mid:
        k = by_idx[l.rsplit("_", 1)[1]]
        k[0] += dep_mid[l]; k[1] += time_mid[l]; k[2] += dep_all[l]; k[3] += time_all[l]; k[4] += n_seg[l]
    s, lost, info = {}, {}, {}
    for lane in lanes:
        dm, tm, da, ta, ns = by_idx[lane.rsplit("_", 1)[1]]
        if tm == 0 or ns == 0:
            raise RuntimeError(f"{lane}: doygun yeşil ölçülemedi")
        s[lane] = dm / tm
        lost[lane] = (ta - da / s[lane]) / ns   # bir yeşil+sarı aralığındaki kayıp (sn)
    for i, (dm, tm, da, ta, ns) in by_idx.items():
        info[f"serit_{i}"] = {"doygun_yesil_sayisi": ns, "olcum_suresi_sn": tm, "gecen_arac": dm}
    return s, lost, info


def lane_flows(scale: float):
    """Rota dosyasındaki akımlardan şerit başına talep (araç/sn), 0–NUM_SECONDS aralığında etkin olanlar."""
    net = ET.parse(config.NET_FILE).getroot()
    lane_of = {}  # (giriş kenarı, çıkış kenarı) -> giriş şeridi
    for c in net.iter("connection"):
        if c.get("tl") == config.TS_ID:
            lane_of[(c.get("from"), c.get("to"))] = f"{c.get('from')}_{c.get('fromLane')}"
    root = ET.parse(config.ROUTE_FILE).getroot()
    routes = {r.get("id"): r.get("edges").split() for r in root.iter("route") if r.get("id")}
    q = defaultdict(float)
    for f in root.iter("flow"):
        if float(f.get("begin", 0)) >= config.NUM_SECONDS or float(f.get("end", 1e9)) <= 0:
            continue
        edges = routes[f.get("route")]
        if not f.get("vehsPerHour"):
            raise ValueError("Webster: yalnızca vehsPerHour akımları destekleniyor")
        q[lane_of[(edges[0], edges[1])]] += float(f.get("vehsPerHour")) / 3600 * scale
    return dict(q)


def webster(talep="normal", seeds=tuple(config.WEBSTER_SAT_SEEDS)):
    """Webster programını hesaplar ve results/models/webster_<talep>.json'a yazar. Çıktı: hesap sözlüğü."""
    assert set(seeds) <= set(config.TRAIN_SEEDS)
    scale = config.DEMAND_SCALES[talep]
    s, lost_lane, olcum = measure_saturation(seeds)
    q = lane_flows(scale)

    # faz -> yeşil alan şeritler (ışığın kendi tanımından)
    net = ET.parse(config.NET_FILE).getroot()
    tl = next(t for t in net.iter("tlLogic") if t.get("id") == config.TS_ID)
    phases = [p for p in tl.iter("phase") if is_green(p.get("state"))]
    yellow = [float(p.get("duration")) for p in tl.iter("phase") if "y" in p.get("state")]
    link_lane = {}
    for c in net.iter("connection"):
        if c.get("tl") == config.TS_ID:
            link_lane[int(c.get("linkIndex"))] = f"{c.get('from')}_{c.get('fromLane')}"
    phase_lanes = [{link_lane[i] for i, ch in enumerate(p.get("state")) if ch in "Gg"} for p in phases]

    y, lost_phase = [], []
    for lanes in phase_lanes:
        ratios = {l: q.get(l, 0.0) / s[l] for l in lanes}
        crit = max(ratios, key=ratios.get)
        y.append(ratios[crit])
        lost_phase.append(sum(lost_lane[l] for l in lanes) / len(lanes))
    Y, L = sum(y), sum(lost_phase)
    doygun = Y >= 1
    C0 = config.WEBSTER_MAX_CYCLE if doygun else min(config.WEBSTER_MAX_CYCLE, (1.5 * L + 5) / (1 - Y))
    lo = config.MIN_GREEN  # en kısa yeşil (5 sn): GA alt sınırı ve SUMO-RL min_green ile aynı
    # Kurulabilir en kısa çevrim: her faz en az lo sn yeşil + sarılar. C0 bundan kısaysa
    # (bu kavşakta ölçülen kayıp süre çok küçük olduğu için oluyor) çevrim bu alt sınıra çekilir.
    C_min = len(y) * lo + sum(yellow)
    C = max(C0, C_min)
    g_eff = [(C - L) * yi / Y for yi in y]
    g_show = [g + lp - yl for g, lp, yl in zip(g_eff, lost_phase, yellow)]
    durations = [int(round(min(config.WEBSTER_MAX_GREEN, max(lo, g)))) for g in g_show]
    out = {
        "talep": talep, "talep_olcegi": scale, "olcum_tohumlari": list(seeds),
        "doygun_akis_arac_sn": {l: round(v, 3) for l, v in s.items()},
        "doygun_akis_arac_sa": {l: round(v * 3600) for l, v in s.items()},
        "olcum_ozeti": olcum,
        "faz_kayip_sn": [round(v, 2) for v in lost_phase],
        "akim_arac_sa": {l: round(v * 3600, 1) for l, v in q.items()},
        "y": [round(v, 3) for v in y], "Y": round(Y, 3), "L": round(L, 2),
        "doygun_mu": doygun, "C0_formul": round(C0, 1), "C_kurulabilir_alt_sinir": C_min,
        "C_kullanilan": round(C, 1),
        "etkin_yesil_sn": [round(v, 1) for v in g_eff], "yesil_sureler_sn": durations,
        "cevrim_sn": sum(durations) + sum(yellow),
    }
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (config.MODELS_DIR / f"webster_{talep}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--talep", default="normal", choices=list(config.DEMAND_SCALES))
    args = ap.parse_args()
    out = webster(args.talep)
    for k, v in out.items():
        print(f"{k:24}: {v}")

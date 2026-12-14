"""Şok senaryoları: talep şoku için rota dosyası üretme, sensör arızası için gözlem bozma.

S1 / S2 (talep şoku): Şok aralığında (config.SHOCK_START–SHOCK_END) ilgili kollardaki her akıma
    (flow) aynı rotada ek bir akım eklenir. Ek akımın yoğunluğu = (çarpan − 1) × normal yoğunluk.
    Böylece şok aralığında toplam talep çarpan katına çıkar, öncesi ve sonrası aynen kalır.
S3 (sensör arızası): Şok aralığında yöntemin gördüğü gözlemde seçilen şeritlerin yoğunluk ve
    kuyruk değeri 0 yapılır. SUMO'daki gerçek trafik değişmez, yalnızca yöntem yanlış görür.
"""
from __future__ import annotations

import hashlib
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

import config

GENERATED_DIR = config.SCENARIO_DIR / "generated"
VEHICLE_TAGS = ("flow", "vehicle", "trip")


def _first_edge(el, routes: dict) -> str | None:
    """Bir akışın ya da aracın (flow / vehicle / trip) giriş kenarını döndürür."""
    if el.get("from"):
        return el.get("from")
    if el.get("route"):
        return routes.get(el.get("route"))
    r = el.find("route")
    return r.get("edges").split()[0] if r is not None else None


def _start(el) -> float:
    return float(el.get("begin", el.get("depart", 0)))


def make_shock_route(base_route: Path, scenario: str) -> Path:
    """Talep şoku senaryosu için rota dosyası üretir ve yolunu döndürür."""
    spec = config.SCENARIOS[scenario]
    carpan, kollar = spec["carpan"], spec["kollar"]
    start, end = config.SHOCK_START, config.SHOCK_END

    tree = ET.parse(base_route)
    root = tree.getroot()
    routes = {r.get("id"): r.get("edges").split()[0] for r in root.iter("route") if r.get("id")}

    extra = []
    for el in root.findall("flow"):
        b, e = float(el.get("begin", 0)), float(el.get("end", 1e9))
        if e <= start or b >= end:
            continue  # şok aralığında etkin olmayan akım
        if kollar is not None and _first_edge(el, routes) not in kollar:
            continue
        new = ET.Element("flow", dict(el.attrib))
        for child in el:  # rota akımın içinde tanımlıysa onu da kopyala
            new.append(child)
        new.set("id", el.get("id") + "_sok")
        new.set("begin", str(start))
        new.set("end", str(end))
        if el.get("vehsPerHour"):
            new.set("vehsPerHour", str(float(el.get("vehsPerHour")) * (carpan - 1)))
        elif el.get("probability"):
            new.set("probability", str(min(1.0, float(el.get("probability")) * (carpan - 1))))
        elif el.get("period"):
            new.set("period", str(float(el.get("period")) / (carpan - 1)))
        else:
            raise ValueError(f"{el.get('id')}: akım yoğunluğu (vehsPerHour/probability/period) okunamadı")
        extra.append(new)
    if not extra:
        raise ValueError(f"{scenario}: şok aralığında eklenecek akım bulunamadı (kollar={kollar})")
    if any(root.iter("vehicle")) or any(root.iter("trip")):
        print("UYARI: rota dosyasında tek tek tanımlı araçlar var; talep şoku yalnızca flow'lara uygulanır.")

    # SUMO araçları kalkış sırasına göre okur: önce rota/tip tanımları, sonra araçlar başlangıca göre sıralı
    vehicles = [el for el in root if el.tag in VEHICLE_TAGS] + extra
    others = [el for el in root if el.tag not in VEHICLE_TAGS]
    for el in list(root):
        root.remove(el)
    for el in others + sorted(vehicles, key=_start):
        root.append(el)

    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    ET.indent(tree)
    content = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    # Dosya adında içeriğin özeti var: ayar değişirse yeni dosya oluşur, aynıysa var olan kullanılır.
    # (Windows'ta SUMO'nun açık tuttuğu bir dosyanın üzerine yazılamıyor; bu yüzden üzerine yazmıyoruz.)
    digest = hashlib.sha1(content).hexdigest()[:8]
    out = GENERATED_DIR / f"{Path(base_route).name.replace('.rou.xml', '')}__{scenario}__{digest}.rou.xml"
    if not out.exists():
        tmp = out.with_suffix(f".{os.getpid()}.tmp")  # paralel süreçler aynı anda yazarsa çakışmasın
        tmp.write_bytes(content)
        try:
            os.replace(tmp, out)
        except PermissionError:  # başka süreç aynı içeriği az önce yazdı ve SUMO açtı
            tmp.unlink(missing_ok=True)
    return out


def fault_lanes(scenario: str, seed: int, lanes: list[str]) -> list[str]:
    """S3: bu tohumda bozulacak şeritler. Yalnızca tohuma bağlı (aynı tohum -> aynı şeritler).

    k düzeyi: şeritlerin tohuma özgü rastgele sıralamasının ilk k'sı (iç içe alt kümeler).
    Kol karartması: tohuma özgü rastgele bir kolun bütün şeritleri.
    """
    spec = config.SCENARIOS[scenario]
    rng = np.random.default_rng([int(seed), config.S3_LANE_SALT])
    order = [str(x) for x in rng.permutation(sorted(lanes))]
    if spec.get("kol"):
        arms = sorted({ln.rsplit("_", 1)[0] for ln in lanes})
        arm = arms[int(np.random.default_rng([int(seed), config.S3_LANE_SALT, 1]).integers(len(arms)))]
        return sorted(ln for ln in lanes if ln.rsplit("_", 1)[0] == arm)
    if "k" in spec:
        return order[:spec["k"]]
    return list(spec["seritler"])


class SensorFault:
    """S3: şok aralığında gözlemdeki seçilen şeritlerin yoğunluk ve kuyruk değerlerini 0 yapar."""

    def __init__(self, env, lanes: list[str]):
        ts = env.traffic_signals[env.ts_ids[0]]
        n_lanes = len(ts.lanes)
        base = ts.num_green_phases + 1  # faz one-hot + min_green bayrağı
        self.idx = []
        for lane in lanes:
            i = ts.lanes.index(lane)
            self.idx += [base + i, base + n_lanes + i]  # yoğunluk ve kuyruk

    def apply(self, obs, t: float):
        if config.SHOCK_START <= t < config.SHOCK_END:
            obs = np.array(obs, copy=True)
            obs[self.idx] = 0.0
        return obs

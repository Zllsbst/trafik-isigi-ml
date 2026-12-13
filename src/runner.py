"""Ortak koşucu: her yöntem aynı fonksiyonla, aynı ayarlarla test edilir.

Bir koşu = bir yöntem + bir senaryo + bir tohum. Her koşu şunları üretir:
  results/tripinfo/<koşu>.xml     araç başına SUMO çıktısı (git'e girmez)
  results/timeseries/<koşu>.csv   her 5 sn'de duran araç sayısı vb. (şok grafikleri için)
  results/runs/<koşu>.json        ölçütler + koşu bilgisi (tarih, git commit, süre, parametreler)
`collect_summary()` bütün json dosyalarını results/summary_all.csv içinde toplar.

Yöntem (kontrolcü) arayüzü — her yöntem bu üç şeyi sağlar:
    name: str                    yöntem adı, örn. "sabit_zamanli"
    fixed_ts: bool               True ise kavşağın kendi programı çalışır (eylem yok sayılır)
    reset(env) -> None           koşu başında çağrılır (örn. GA burada yeşil süreleri yazar)
    act(obs, env) -> int         her karar anında hangi yeşil fazın yanacağını döndürür
    params() -> dict             run_meta için hiperparametreler

Kavşaktan bağımsızdır: kollar, şeritler ve faz sayısı ortamdan okunur.
"""
from __future__ import annotations

import json
import random
import subprocess
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import config  # SUMO_HOME burada ayarlanır, sumo_rl'den önce gelmeli
import pandas as pd
from rewards import REWARD_FUNCS
from scenarios import SensorFault, fault_lanes, make_shock_route
from sumo_rl import SumoEnvironment

TRIPINFO_DIR = config.RESULTS_DIR / "tripinfo"
TIMESERIES_DIR = config.RESULTS_DIR / "timeseries"
RUNS_DIR = config.RESULTS_DIR / "runs"
SUMMARY_FILE = config.RESULTS_DIR / "summary_all.csv"


# ----------------------------------------------------------------------------
# Yardımcılar
# ----------------------------------------------------------------------------
def git_commit() -> str:
    """Koşunun hangi kod sürümüyle yapıldığını kaydetmek için."""
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=config.ROOT,
                           capture_output=True, text=True).stdout.strip()
        kirli = subprocess.run(["git", "status", "--porcelain", "src"], cwd=config.ROOT,
                               capture_output=True, text=True).stdout.strip()
        return h + ("+degisiklik" if kirli else "")
    except OSError:
        return "bilinmiyor"


def lane_to_edge(lane_id: str) -> str:
    """'n_t_0' -> 'n_t' (SUMO'da şerit adı = kenar adı + '_' + şerit no)."""
    return lane_id.rsplit("_", 1)[0]


def vehicle_arm_lookup(route_file: Path):
    """Araç id'sinden giriş koluna (ilk kenar) giden bir fonksiyon döndürür.

    Ağa hiç giremeyen araçların tripinfo'da şeridi yazmaz; kollarını rota dosyasından buluruz.
    SUMO adlandırması: <flow id="F"> araçları "F.0", "F.1", ... ; <vehicle>/<trip> kendi id'si.
    """
    root = ET.parse(route_file).getroot()
    routes = {r.get("id"): r.get("edges").split()[0] for r in root.iter("route") if r.get("id")}
    first = {}
    for el in root:
        if el.tag not in ("flow", "vehicle", "trip"):
            continue
        if el.get("from"):
            edge = el.get("from")
        elif el.get("route"):
            edge = routes.get(el.get("route"))
        else:  # rota aracın içinde tanımlı
            r = el.find("route")
            edge = r.get("edges").split()[0] if r is not None else None
        first[el.get("id")] = edge

    def lookup(vid: str) -> str:
        # "flow_ns.12" -> "flow_ns"; --scale ile çoğaltılan "flow_ns.12.1" -> ... -> "flow_ns"
        while vid:
            if vid in first:
                return first[vid] or ""
            if "." not in vid:
                return ""
            vid = vid.rsplit(".", 1)[0]
        return ""

    return lookup


def run_id(scenario: str, method: str, reward: str, seed: int) -> str:
    return f"{scenario}__{method}__{reward}__{seed}"


def full_run_id(controller, seed, scenario="S0_normal", reward="-", tag=None, save=True) -> str:
    """Koşunun dosya adı (results/runs/<id>.json). --resume için önceden hesaplanabilir."""
    rid = run_id(scenario, controller.name, reward, seed)
    egitim_tohumu = getattr(controller, "train_seed", None)
    if egitim_tohumu is not None:
        rid += f"__e{egitim_tohumu}"
    if tag:  # aynı anda aynı tohumla koşan farklı bireylerin dosyaları çakışmasın diye
        rid += "__" + tag
    if not save:
        rid = "gecici__" + rid
    return rid


def run_done(controller, **kw) -> bool:
    return (RUNS_DIR / f"{full_run_id(controller, **{k: kw[k] for k in kw if k in ('seed', 'scenario', 'reward', 'tag', 'save')})}.json").exists()


# ----------------------------------------------------------------------------
# Kırmızı süre takibi (adalet ölçütü): her kolun en uzun "yeşil görmeme" süresi
# ----------------------------------------------------------------------------
class RedTimer:
    """Her simülasyon saniyesinde ışığın durumunu okur.

    Bir kolun herhangi bir hareketi yeşilse ('G' ya da 'g') o kol yeşil sayılır.
    Sarı ve kırmızı "yeşil değil" sayılır.
    """

    def __init__(self, conn, ts_id: str):
        self.conn = conn
        self.ts_id = ts_id
        # link sırası -> giriş kolu (kenar)
        links = conn.trafficlight.getControlledLinks(ts_id)
        self.link_arm = [lane_to_edge(l[0][0]) if l else None for l in links]
        self.arms = sorted({a for a in self.link_arm if a})
        self.since_green = {a: 0 for a in self.arms}
        self.max_red = {a: 0 for a in self.arms}
        # Yeşil süre ölçümü: içinde yeşil olan ışık durumu değişmeden kaç saniye sürdü
        self.prev_state = None
        self.green_run = 0     # şu anki yeşilin süresi (sn)
        self.max_green = 0     # koşudaki en uzun yeşil (sn)

    def tick(self):
        state = self.conn.trafficlight.getRedYellowGreenState(self.ts_id)
        if any(c in "Gg" for c in state):
            self.green_run = self.green_run + 1 if state == self.prev_state else 1
            self.max_green = max(self.max_green, self.green_run)
        else:
            self.green_run = 0
        self.prev_state = state
        green = {self.link_arm[i] for i, c in enumerate(state) if c in "Gg" and self.link_arm[i]}
        for a in self.arms:
            if a in green:
                self.since_green[a] = 0
            else:
                self.since_green[a] += 1
                self.max_red[a] = max(self.max_red[a], self.since_green[a])


# ----------------------------------------------------------------------------
# tripinfo okuma
# ----------------------------------------------------------------------------
def read_tripinfo(path: Path, arms: list[str], arm_of) -> dict:
    """Araç başına çıktıdan ölçütleri hesaplar.

    Üç tür araç var:
      bitiren   : yolculuğunu tamamladı (arrival > 0)
      bitmeyen  : ağa girdi ama simülasyon bitince hâlâ yoldaydı (arrival = -1)
      giremeyen : hiç ağa giremedi, girişte bekledi (depart = -1)
    Bekleme ölçütleri ağa girişte beklenen süreyi (departDelay) ayrıca sayar; aksi halde
    kavşak kilitlendikçe sonuç daha iyi görünürdü.
    """
    trips = ET.parse(path).getroot().findall("tripinfo")
    rows = []
    for t in trips:
        depart = float(t.get("depart", -1))
        arrival = float(t.get("arrival", -1))
        e = t.find("emissions")
        rows.append({
            "durum": "giremeyen" if depart < 0 else ("bitmeyen" if arrival < 0 else "bitiren"),
            "kol": arm_of(t.get("id")),
            "bekleme": float(t.get("waitingTime", 0)),
            "giris_gecikmesi": float(t.get("departDelay", 0)),
            "zaman_kaybi": float(t.get("timeLoss", 0)),
            "co2": float(e.get("CO2_abs", 0)) if e is not None else 0.0,
            "yakit": float(e.get("fuel_abs", 0)) if e is not None else 0.0,
        })
    df = pd.DataFrame(rows)
    df["toplam_bekleme"] = df["bekleme"] + df["giris_gecikmesi"]
    bit = df[df.durum == "bitiren"]
    girdi = df[df.durum != "giremeyen"]

    m = {
        "gecen_arac": len(bit),
        "bitmeyen_arac": int((df.durum == "bitmeyen").sum()),
        "giremeyen_arac": int((df.durum == "giremeyen").sum()),
        # eski tanım (yalnızca bitirenler) — önceki baz sonuçla karşılaştırma için
        "ort_bekleme_sn": bit.bekleme.mean(),
        "max_bekleme_sn": girdi.bekleme.max(),
        "ort_zaman_kaybi_sn": bit.zaman_kaybi.mean(),
        # girişte bekleme dahil, bütün araçlar — ana ölçüt
        "ort_giris_gecikmesi_sn": df.giris_gecikmesi.mean(),
        "ort_toplam_bekleme_sn": df.toplam_bekleme.mean(),
        "max_toplam_bekleme_sn": df.toplam_bekleme.max(),
        # çevre (ağa giren bütün araçlar; birim mg, SUMO tripinfo belgesine göre)
        "toplam_co2_mg": girdi.co2.sum(),
        "toplam_yakit_mg": girdi.yakit.sum(),
    }
    # adalet: kol başına toplam bekleme (giremeyen araçlar dahil)
    kol_ort = df[df.kol != ""].groupby("kol").toplam_bekleme.mean()
    for a in arms:
        m[f"kol_{a}_ort_toplam_bekleme_sn"] = kol_ort.get(a, float("nan"))
    if len(kol_ort):
        m["kol_bekleme_farki_sn"] = kol_ort.max() - kol_ort.min()
    return m


# ----------------------------------------------------------------------------
# Tek koşu
# ----------------------------------------------------------------------------
def run_episode(controller, seed: int, scenario: str = "S0_normal", reward: str = "-",
                route_file: Path | None = None, save: bool = True, tag: str = "",
                reward_fn=None, scale: float | None = None) -> dict:
    """Bir yöntemi bir senaryo ve bir tohumda 3600 sn koşturur, ölçütleri döndürür.

    save=False: duman testi / eğitim içi değerlendirme. Ölçütler döner ama results/runs ve
    timeseries'e yazılmaz, böylece summary_all.csv'ye karışmaz.
    tag: dosya adına eklenen ek etiket (örn. GA bireyi "33-6-33-6").
    reward: ödül tanımının adı (config.RL_REWARDS, kodu src/rewards.py). reward_fn verilirse o kullanılır.
    scale: talep ölçeği; verilmezse senaryonun talep seviyesinden (config.DEMAND_SCALES) gelir.
    Kontrolcüde `learn(obs, action, reward, next_obs, terminal)` varsa her adımda çağrılır (eğitim).
    Bölüm süre dolunca KESİLİR (truncated), gerçek bitiş değildir: terminal=False gider, böylece
    ajan son geçişte de sonraki durumun değeriyle hedef kurar (bootstrap).
    """
    spec = config.SCENARIOS[scenario]
    route = Path(route_file or config.ROUTE_FILE)
    if spec["tur"] == "talep":
        route = make_shock_route(route, scenario)

    for d in (TRIPINFO_DIR, TIMESERIES_DIR, RUNS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    egitim_tohumu = getattr(controller, "train_seed", None)
    rid = full_run_id(controller, seed, scenario, reward, tag, save)
    trip_file = TRIPINFO_DIR / f"{rid}.xml"
    if reward_fn is None and reward in REWARD_FUNCS:
        reward_fn = REWARD_FUNCS[reward]
    extra = {"reward_fn": reward_fn} if reward_fn is not None else {}
    if scale is None:
        scale = config.DEMAND_SCALES[spec.get("talep", "normal")]

    env_kwargs = dict(
        net_file=str(config.NET_FILE),
        route_file=str(route),
        single_agent=True,
        use_gui=False,
        num_seconds=config.NUM_SECONDS,
        fixed_ts=controller.fixed_ts,
        sumo_seed=seed,
        sumo_warnings=False,
        additional_sumo_cmd=(
            f"--tripinfo-output {trip_file} "
            "--tripinfo-output.write-unfinished --tripinfo-output.write-undeparted "
            f"--device.emissions.probability 1 --no-step-log --scale {scale}"
        ),
        **extra,
    )
    t0 = time.perf_counter()
    env, obs, info = start_env(env_kwargs, rid)
    ts_id = env.ts_ids[0]
    red = RedTimer(env.sumo, ts_id)

    # Her simülasyon saniyesinde kırmızı süre sayacını çalıştır
    orig_step = env._sumo_step

    def step_and_tick():
        orig_step()
        red.tick()

    env._sumo_step = step_and_tick

    controller.reset(env)
    bozuk = fault_lanes(scenario, seed, env.traffic_signals[ts_id].lanes) if spec["tur"] == "sensor" else []
    fault = SensorFault(env, bozuk) if bozuk else None
    tsig = env.traffic_signals[ts_id]
    guard = not controller.fixed_ts and config.MAX_GREEN is not None
    n_forced = 0
    learns = hasattr(controller, "learn")  # Q-Learning / DQN eğitim modunda öğrenir
    series = []
    toplam_odul = 0.0
    done = False
    t = 0.0
    while not done:
        seen = fault.apply(obs, t) if fault else obs  # yöntemin gördüğü gözlem
        action = controller.act(seen, env)
        # En uzun yeşil (config.MAX_GREEN, bütün uyarlamalı yöntemlerde): mevcut faz korunursa yeşil bu adımın
        # sonunda sınırı aşacaksa eylem, faz sırasındaki bir SONRAKİ yeşil faza ((faz + 1) mod faz sayısı)
        # çevrilir. Öğrenen yöntem gerçekten uygulanan eylemden öğrenir.
        if guard and int(action) == tsig.green_phase and red.green_run + env.delta_time > config.MAX_GREEN:
            action = (tsig.green_phase + 1) % tsig.num_green_phases
            n_forced += 1
        obs, r, terminated, truncated, info = env.step(action)  # type: ignore
        done = terminated or truncated
        t = info["step"]
        toplam_odul += float(r)
        if learns:
            controller.learn(seen, action, float(r), fault.apply(obs, t) if fault else obs, terminated)
        series.append({
            "t": t,
            "duran_arac": info["system_total_stopped"],
            "toplam_bekleme_sn": info["system_total_waiting_time"],
        })
    env.close()  # tripinfo dosyası burada yazılıp kapanır
    sure = time.perf_counter() - t0

    ts_df = pd.DataFrame(series)
    if save:
        ts_df.to_csv(TIMESERIES_DIR / f"{rid}.csv", index=False)

    row = {"senaryo": scenario, "yontem": controller.name, "odul": reward, "tohum": seed,
           "egitim_tohumu": "-" if egitim_tohumu is None else egitim_tohumu, "talep_olcegi": scale}
    row["ort_duran_arac"] = ts_df.duran_arac.mean()
    row["max_duran_arac"] = int(ts_df.duran_arac.max())
    # Şok aralığı ölçütleri (S0'da da hesaplanır, bozulma yüzdesi için karşılaştırma tabanı olur)
    w = ts_df[(ts_df.t > config.SHOCK_START) & (ts_df.t <= config.SHOCK_END)]
    row["zirve_kuyruk_sok"] = int(w.duran_arac.max())
    row["sok_alan_arac_sn"] = float(w.duran_arac.sum() * env.delta_time)  # eğri altı alan
    row["toplam_odul"] = toplam_odul
    row.update(read_tripinfo(trip_file, red.arms, vehicle_arm_lookup(route)))
    for a in red.arms:
        row[f"kol_{a}_max_kirmizi_sn"] = red.max_red[a]
    row["max_kirmizi_sn"] = max(red.max_red.values())
    row["max_yesil_sn"] = red.max_green
    row["zorunlu_faz_degisimi"] = n_forced
    row["bozuk_seritler"] = " ".join(bozuk) if bozuk else "-"

    meta = {
        "tarih": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "sure_sn": round(sure, 1),
        "ag": str(config.NET_FILE.relative_to(config.ROOT)),
        "rota": str(route.relative_to(config.ROOT)) if route.is_relative_to(config.ROOT) else str(route),
        "num_seconds": config.NUM_SECONDS,
        "parametreler": controller.params(),
    }
    row["sure_sn"] = meta["sure_sn"]
    if not save:
        return row
    with open(RUNS_DIR / f"{rid}.json", "w", encoding="utf-8") as f:
        json.dump({"olcutler": row, "meta": meta}, f, ensure_ascii=False, indent=1, default=float)
    return row


# ----------------------------------------------------------------------------
# Paralel koşu ve toplama
# ----------------------------------------------------------------------------
def _job(args):
    controller, kwargs = args
    return run_episode(controller, **kwargs)


START_ATTEMPTS = 3  # SUMO'ya bağlanma denemesi (her denemede yeni boş port)


def _log_error(msg: str):
    logs = config.RESULTS_DIR / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with open(logs / "kosu_hatalari.log", "a", encoding="utf-8") as f:
        f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}\n")


def start_env(env_kwargs: dict, rid: str):
    """SUMO'yu başlatır ve bağlanır; bağlantı kurulamazsa en fazla START_ATTEMPTS kez yeniden dener.

    Port: TraCI her denemede işletim sisteminden boş bir port ister (sumolib getFreeSocketPort, port 0'a
    bağlanıp OS'nin verdiği rastgele boş port). Aynı port üzerinde TraCI zaten ~60 sn bekler ("Could not
    connect ... Retrying" satırları: SUMO yük altında portu geç açıyor). Bu fonksiyon onun üstüne, deneme
    tamamen başarısız olursa yeni SUMO süreci + yeni port ile tekrar dener. Yalnızca başlangıçta yeniden
    denenir (henüz hiçbir adım/öğrenme yapılmamıştır). Üç deneme de başarısız olursa hata fırlatılır:
    sessizce geçilmez, sahte bir sonuç yazılmaz.
    """
    import traci
    last = None
    for attempt in range(1, START_ATTEMPTS + 1):
        env = None
        try:
            env = SumoEnvironment(**env_kwargs)
            obs, info = env.reset()
            if attempt > 1:
                _log_error(f"{rid}: {attempt}. denemede bağlandı")
            return env, obs, info
        except (traci.exceptions.TraCIException, traci.exceptions.FatalTraCIError, OSError) as e:
            last = e
            _log_error(f"{rid}: SUMO bağlantısı başarısız (deneme {attempt}/{START_ATTEMPTS}): {e!r}")
            try:
                if env is not None:
                    env.close()
            except Exception:  # noqa: BLE001
                pass
            time.sleep(2 * attempt + random.random())
    raise RuntimeError(f"{rid}: SUMO'ya {START_ATTEMPTS} denemede bağlanılamadı, son hata: {last!r}")


def _safe_job(args):
    """Hata veren koşu tüm işi durdurmasın: hata results/logs/kosu_hatalari.log'a yazılır, None döner."""
    try:
        return _job(args)
    except Exception as e:  # noqa: BLE001
        import traceback
        controller, kwargs = args
        logs = config.RESULTS_DIR / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        with open(logs / "kosu_hatalari.log", "a", encoding="utf-8") as f:
            f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {controller.name} {kwargs}: {e!r}\n"
                    f"{traceback.format_exc()}\n")
        print(f"HATA: {controller.name} {kwargs}: {e!r}", flush=True)
        return None


def run_many(jobs: list[tuple], processes: int | None = None, safe: bool = False) -> list[dict]:
    """jobs = [(controller, {"seed": 101, ...}), ...] listesini paralel koşturur.

    safe=True: hata veren koşu loglanır ve atlanır (sonuç listesinde None).
    Windows'ta bu fonksiyonu çağıran script `if __name__ == "__main__":` içinde olmalı.
    """
    processes = processes or config.N_PROCESSES
    with Pool(min(processes, len(jobs))) as pool:
        return pool.map(_safe_job if safe else _job, jobs, chunksize=1)


# Sensör kullanmayan yöntemler S3 (sensör arızası) senaryosundan etkilenmez: fizik aynı, gözlem kullanılmaz.
# Şartname bölüm 7: bunların S3 satırları yeniden koşulmaz, S0_normal satırlarından kopyalanır (kopya_S0 = True).
SENSORSUZ_YONTEMLER = ("sabit_zamanli", "webster", "genetik_algoritma")


def collect_summary() -> pd.DataFrame:
    """results/runs/*.json -> results/summary_all.csv (uzun biçim, koşu başına bir satır)."""
    rows = []
    for p in sorted(RUNS_DIR.glob("*.json")):
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        rows.append({**d["olcutler"], "sure_sn": d["meta"]["sure_sn"], "git_commit": d["meta"]["git_commit"],
                     "tarih": d["meta"]["tarih"]})
    df = pd.DataFrame(rows)
    if df.empty:
        df.to_csv(SUMMARY_FILE, index=False)
        return df
    df["kopya_S0"] = False
    base = df[(df["senaryo"] == "S0_normal") & df["yontem"].isin(SENSORSUZ_YONTEMLER)]
    copies = []
    for sc in config.TEST_SCENARIOS_SENSOR:
        c = base.copy()
        c["senaryo"], c["kopya_S0"] = sc, True
        copies.append(c)
    df = pd.concat([df, *copies], ignore_index=True)
    df.to_csv(SUMMARY_FILE, index=False)
    return df

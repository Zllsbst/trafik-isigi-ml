import os

if os.name == "nt":
    os.environ["SUMO_HOME"] = r"C:\Program Files (x86)\SUMO"
else:
    import sumo
    os.environ["SUMO_HOME"] = sumo.SUMO_HOME

import xml.etree.ElementTree as ET
import pandas as pd
from sumo_rl import SumoEnvironment

NET = "scenarios/2way-single-intersection/single-intersection.net.xml"
ROU = "scenarios/2way-single-intersection/single-intersection-vhvh.rou.xml"
SEEDS = [101, 102, 103, 104, 105]
os.makedirs("results", exist_ok=True)


def read_tripinfo(path):
    trips = ET.parse(path).getroot().findall("tripinfo")
    wait = [float(t.get("waitingTime")) for t in trips]
    loss = [float(t.get("timeLoss")) for t in trips]
    co2, fuel = [], []
    for t in trips:
        e = t.find("emissions")
        if e is not None:
            co2.append(float(e.get("CO2_abs")))
            fuel.append(float(e.get("fuel_abs")))
    n = len(trips)
    return {
        "gecen_arac": n,
        "ort_bekleme_sn": sum(wait) / n if n else 0,
        "max_bekleme_sn": max(wait) if wait else 0,
        "ort_zaman_kaybi_sn": sum(loss) / n if n else 0,
        "toplam_co2_mg": sum(co2),
        "toplam_yakit_mg": sum(fuel),
    }


rows = []
for seed in SEEDS:
    trip_file = f"results/tripinfo_fixed_{seed}.xml"
    env = SumoEnvironment(
        net_file=NET,
        route_file=ROU,
        single_agent=True,
        use_gui=False,
        num_seconds=3600,
        fixed_ts=True,
        sumo_seed=seed,
        sumo_warnings=False,
        additional_sumo_cmd=f"--tripinfo-output {trip_file} --device.emissions.probability 1",
    )
    obs, info = env.reset()
    stopped = []
    done = False
    while not done:
        obs, reward, terminated, truncated, info = env.step(0)  # type: ignore
        done = terminated or truncated
        stopped.append(info["system_total_stopped"])
    env.close()

    row = {
        "seed": seed,
        "ort_duran_arac": sum(stopped) / len(stopped),
        "max_duran_arac": max(stopped),
    }
    row.update(read_tripinfo(trip_file))
    rows.append(row)

df = pd.DataFrame(rows)
df.to_csv("results/fixed_time_summary.csv", index=False)
print(df.round(2).to_string())
print()
print(df.drop(columns="seed").agg(["mean", "std"]).round(2).to_string())

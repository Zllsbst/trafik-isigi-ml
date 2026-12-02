"""Ortamın yapısını yazdırır: gözlem boyutu, eylem sayısı, şeritler, yeşil fazlar.

Çalıştırma (proje kökünden):
    .\\.venv\\Scripts\\python.exe src\\inspect_env.py
"""
import config  # SUMO_HOME burada ayarlanır, sumo_rl'den önce gelmeli
from sumo_rl import SumoEnvironment

env = SumoEnvironment(
    net_file=str(config.NET_FILE),
    route_file=str(config.ROUTE_FILE),
    single_agent=True,
    use_gui=False,
    num_seconds=config.NUM_SECONDS,
    sumo_seed=config.TRAIN_SEEDS[0],
    sumo_warnings=False,
)
obs, info = env.reset()

print("Gözlem uzayı :", env.observation_space)
print("Eylem uzayı  :", env.action_space)
print("İlk gözlem   :", obs)

ts = env.traffic_signals[config.TS_ID]
# Öznitelik adları sürüme göre değişebilir; olmayanı atla.
for ad in ["lanes", "out_lanes", "green_phases", "num_green_phases", "min_green", "delta_time", "yellow_time"]:
    deger = getattr(ts, ad, "<yok>")
    if ad == "green_phases" and deger != "<yok>":
        deger = [p.state for p in deger]
    print(f"{ad:16}: {deger}")

env.close()

import os

if os.name == "nt":   # Windows: çalışan resmi kurulum
    os.environ["SUMO_HOME"] = r"C:\Program Files (x86)\SUMO"
else:                 # Colab / Linux: pip ile kurulan SUMO
    import sumo
    os.environ["SUMO_HOME"] = sumo.SUMO_HOME

from sumo_rl import SumoEnvironment

NET = "scenarios/2way-single-intersection/single-intersection.net.xml"
ROU = "scenarios/2way-single-intersection/single-intersection-vhvh.rou.xml"

env = SumoEnvironment(
    net_file=NET,
    route_file=ROU,
    single_agent=True,
    use_gui=False,
    num_seconds=3600,
    fixed_ts=True,
    sumo_seed=101,
)
obs, info = env.reset()
done = False
while not done:
    obs, reward, terminated, truncated, info = env.step(0)  # type: ignore
    done = terminated or truncated
print(info)
env.close()
"""Tek bir 3600 sn'lik simülasyonun gerçek (duvar saati) süresini ölçer.

İki mod ölçülür:
  - sabit: fixed_ts=True (sabit zamanlı / GA böyle koşar)
  - rl   : her 5 sn'de bir eylem seçilir (Q-Learning / DQN / kural tabanlı böyle koşar)
Çalıştırma: .\\.venv\\Scripts\\python.exe src\\time_one_sim.py
"""
import time

import config  # SUMO_HOME burada ayarlanır
from sumo_rl import SumoEnvironment


def olc(fixed: bool) -> float:
    env = SumoEnvironment(
        net_file=str(config.NET_FILE),
        route_file=str(config.ROUTE_FILE),
        single_agent=True,
        use_gui=False,
        num_seconds=config.NUM_SECONDS,
        fixed_ts=fixed,
        sumo_seed=config.TRAIN_SEEDS[0],
        sumo_warnings=False,
    )
    t0 = time.perf_counter()
    env.reset()
    adim = 0
    done = False
    while not done:
        eylem = env.action_space.sample()
        _, _, terminated, truncated, _ = env.step(eylem)  # type: ignore
        done = terminated or truncated
        adim += 1
    sure = time.perf_counter() - t0
    env.close()
    print(f"{'sabit' if fixed else 'rl':5}: {sure:6.1f} sn, {adim} adım")
    return sure


if __name__ == "__main__":
    olc(fixed=True)
    olc(fixed=False)

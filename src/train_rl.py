"""Q-Learning ve DQN eğitimi (ödül tanımı başına ayrı model).

Her bölüm (episode) = 3600 sn'lik bir simülasyon; tohum eğitim tohumları (1–10) içinde sırayla döner.
Bölüm ölçütleri ortak koşucudan (runner.run_episode) gelir, öğrenme eğrisi bunlardan çizilir.

Çalıştırma (proje kökünden):
    .\\.venv\\Scripts\\python.exe src\\train_rl.py --algo qlearning --reward queue
    .\\.venv\\Scripts\\python.exe src\\train_rl.py --algo all --reward all     # 6 model paralel
    ... --resume      yarıda kalan eğitime devam
    ... --smoke       duman testi: 2 kısa bölüm, ayrı dosyalara yazar
Çıktılar:
    results/models/<algo>_<odul>.npz / .pt        son model (+ checkpoint aynı dosyada)
    results/learning/<algo>_<odul>.csv            bölüm başına ölçütler (öğrenme eğrisi)
    results/logs/<algo>_<odul>_train.log
"""
import argparse
import json
import time
from datetime import datetime
from multiprocessing import Pool

import config
import pandas as pd
from agents.common import linear_epsilon
from runner import git_commit, run_episode

ALGOS = ["qlearning", "dqn"]
CHECKPOINT_EVERY = 5  # bölüm


def make_agent(algo):
    if algo == "qlearning":
        from agents.qlearning import QLearningAgent
        return QLearningAgent()
    from agents.dqn import DQNAgent
    return DQNAgent()


def model_path(algo, reward, smoke=False):
    tag = "_duman" if smoke else ""
    ext = ".npz" if algo == "qlearning" else ".pt"
    return config.MODELS_DIR / f"{algo}_{reward}{tag}{ext}"


def train(algo, reward, episodes, resume=False, smoke=False):
    tag = f"{algo}_{reward}" + ("_duman" if smoke else "")
    logs = config.RESULTS_DIR / "logs"
    learning = config.RESULTS_DIR / "learning"
    for d in (logs, learning, config.MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    mpath = model_path(algo, reward, smoke)
    curve_path = learning / f"{tag}.csv"
    state_path = config.MODELS_DIR / f"{tag}_egitim_durumu.json"
    logf = open(logs / f"{tag}_train.log", "a", encoding="utf-8")

    def log(msg):
        line = f"[{datetime.now():%H:%M:%S}] {tag}: {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    agent = make_agent(algo)
    start_ep, curve = 0, []
    if resume and state_path.exists() and mpath.exists():
        agent.load(mpath)
        st = json.loads(state_path.read_text(encoding="utf-8"))
        start_ep = st["bolum"]
        curve = pd.read_csv(curve_path).to_dict("records") if curve_path.exists() else []
        curve = [c for c in curve if c["bolum"] < start_ep]
        log(f"checkpoint yüklendi, bölüm {start_ep}'den devam")
    log(f"başladı: {episodes} bölüm, ödül {reward}, ayarlar {agent.params()}")

    t_all = time.perf_counter()
    for ep in range(start_ep, episodes):
        seed = config.TRAIN_SEEDS[ep % len(config.TRAIN_SEEDS)]
        agent.training = True
        agent.epsilon = linear_epsilon(ep, episodes)
        row = run_episode(agent, seed=seed, reward=reward, save=False, tag="egitim")
        curve.append({"bolum": ep, "tohum": seed, "epsilon": round(agent.epsilon, 4),
                      "toplam_odul": row["toplam_odul"], "ort_toplam_bekleme_sn": row["ort_toplam_bekleme_sn"],
                      "ort_duran_arac": row["ort_duran_arac"], "gecen_arac": row["gecen_arac"],
                      "giremeyen_arac": row["giremeyen_arac"], "sure_sn": row["sure_sn"]})
        log(f"bölüm {ep:3d} tohum {seed:2d} ε={agent.epsilon:.3f} ödül={row['toplam_odul']:9.2f} "
            f"ort_toplam_bekleme={row['ort_toplam_bekleme_sn']:7.2f} sn ({row['sure_sn']} sn)")
        pd.DataFrame(curve).to_csv(curve_path, index=False)
        if (ep + 1) % CHECKPOINT_EVERY == 0 or ep + 1 == episodes:
            agent.save(mpath)
            state_path.write_text(json.dumps({
                "bolum": ep + 1, "toplam_bolum": episodes, "odul": reward, "algo": algo,
                "tarih": datetime.now().isoformat(timespec="seconds"), "git_commit": git_commit(),
                "parametreler": agent.params(),
                "sure_dk": round((time.perf_counter() - t_all) / 60, 1),
            }, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"BİTTİ: {(time.perf_counter() - t_all) / 60:.1f} dk")
    return tag


def _train_job(args):
    return train(*args)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="all", choices=ALGOS + ["all"])
    ap.add_argument("--reward", default="all", choices=config.RL_REWARDS + ["all"])
    ap.add_argument("--episodes", type=int, default=config.RL_EPISODES)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    algos = ALGOS if args.algo == "all" else [args.algo]
    rewards = config.RL_REWARDS if args.reward == "all" else [args.reward]
    episodes = 2 if args.smoke else args.episodes
    jobs = [(a, r, episodes, args.resume, args.smoke) for a in algos for r in rewards]
    if len(jobs) == 1:
        train(*jobs[0])
    else:
        with Pool(min(len(jobs), config.N_PROCESSES)) as pool:
            pool.map(_train_job, jobs)

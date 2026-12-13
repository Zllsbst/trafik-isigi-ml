"""Q-Learning ve DQN eğitimi (şartname bölüm 4–5): ödül tanımı × bağımsız eğitim tohumu başına ayrı model.

Her bölüm (episode) = 3600 sn'lik bir simülasyon, normal talepte; trafik tohumu eğitim tohumları (1–10)
içinde sırayla döner. Ajanın kendi rastgeleliği (keşif, ağ başlangıcı) --tohum ile belirlenir.
  - Q-Learning: ε bölüm başına, bölümlerin ilk %70'inde 1.0 -> 0.05.
  - DQN: ε adım başına, toplam adımların ilk %50'sinde 1.0 -> 0.05. Ödül sabit bir ölçeğe bölünür
    (results/kalibrasyon/dqn_odul_olcegi.json, calibrate_obs.py üretir).
  - Her RL_EVAL_EVERY bölümde bir AÇGÖZLÜ değerlendirme (ε = 0, öğrenme kapalı) yapılır, eğitim tohumu
    RL_EVAL_SEED'de. Öğrenme eğrisi bu değerlendirmelerden çizilir (keşifli eğitim bölümlerinden değil).

Çalıştırma (proje kökünden):
    .\\.venv\\Scripts\\python.exe src\\train_rl.py --algo qlearning --reward kuyruk --tohum 0
    .\\.venv\\Scripts\\python.exe src\\train_rl.py --algo all --reward all --tohum all   # 18 model paralel
    ... --resume      yarıda kalan eğitime devam (bitmiş modeller atlanır)
    ... --smoke       duman testi: 2 kısa bölüm, ayrı dosyalara yazar
Çıktılar (<k> = q ya da dqn):
    results/models/<k>_<odul>_<tohum>.npz / .pt         model (+ checkpoint)
    results/learning/<k>_<odul>_<tohum>.csv             eğitim bölümleri (ödül, ε, ölçütler)
    results/learning/<k>_<odul>_<tohum>_deger.csv       açgözlü değerlendirmeler (öğrenme eğrisi)
    results/logs/<k>_<odul>_<tohum>_train.log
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
KISA = {"qlearning": "q", "dqn": "dqn"}
CHECKPOINT_EVERY = 5  # bölüm
STEPS_PER_EPISODE = config.NUM_SECONDS // 5  # SUMO-RL delta_time = 5 sn -> 720 karar adımı


def make_agent(algo, reward, seed, episodes):
    if algo == "qlearning":
        from agents.qlearning import QLearningAgent
        return QLearningAgent(seed=seed)
    from agents.dqn import DQNAgent
    scales = json.loads(config.DQN_REWARD_SCALE_FILE.read_text(encoding="utf-8"))
    return DQNAgent(seed=seed, reward_scale=scales[reward]["olcek"],
                    eps_total_steps=episodes * STEPS_PER_EPISODE)


def run_tag(algo, reward, seed, smoke=False):
    return f"{KISA[algo]}_{reward}_{seed}" + ("_duman" if smoke else "")


def model_path(algo, reward, seed, smoke=False):
    ext = ".npz" if algo == "qlearning" else ".pt"
    return config.MODELS_DIR / f"{run_tag(algo, reward, seed, smoke)}{ext}"


def evaluate(agent, reward):
    """Açgözlü değerlendirme: keşif yok, öğrenme yok, sabit eğitim tohumu."""
    eps, agent.training, agent.epsilon = agent.epsilon, False, 0.0
    row = run_episode(agent, seed=config.RL_EVAL_SEED, reward=reward, save=False, tag="deger")
    agent.training, agent.epsilon = True, eps
    return row


def train(algo, reward, seed, episodes, resume=False, smoke=False):
    assert config.RL_EVAL_SEED in config.TRAIN_SEEDS
    tag = run_tag(algo, reward, seed, smoke)
    logs = config.RESULTS_DIR / "logs"
    learning = config.RESULTS_DIR / "learning"
    for d in (logs, learning, config.MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    mpath = model_path(algo, reward, seed, smoke)
    curve_path = learning / f"{tag}.csv"
    eval_path = learning / f"{tag}_deger.csv"
    state_path = config.MODELS_DIR / f"{tag}_egitim_durumu.json"
    logf = open(logs / f"{tag}_train.log", "a", encoding="utf-8")

    def log(msg):
        line = f"[{datetime.now():%H:%M:%S}] {tag}: {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    agent = make_agent(algo, reward, seed, episodes)
    start_ep, curve, evals = 0, [], []
    if resume and state_path.exists() and mpath.exists():
        st = json.loads(state_path.read_text(encoding="utf-8"))
        if st["bolum"] >= episodes:
            log("zaten bitmiş, atlanıyor")
            return tag
        agent.load(mpath)
        start_ep = st["bolum"]
        curve = pd.read_csv(curve_path).to_dict("records") if curve_path.exists() else []
        curve = [c for c in curve if c["bolum"] < start_ep]
        evals = pd.read_csv(eval_path).to_dict("records") if eval_path.exists() else []
        evals = [c for c in evals if c["bolum"] <= start_ep]
        log(f"checkpoint yüklendi, bölüm {start_ep}'den devam")
    log(f"başladı: {episodes} bölüm, ödül {reward}, eğitim tohumu {seed}, ayarlar {agent.params()}")

    def do_eval(ep_done):
        r = evaluate(agent, reward)
        evals.append({"bolum": ep_done, "tohum": config.RL_EVAL_SEED, "toplam_odul": r["toplam_odul"],
                      "ort_toplam_bekleme_sn": r["ort_toplam_bekleme_sn"], "ort_duran_arac": r["ort_duran_arac"],
                      "gecen_arac": r["gecen_arac"], "giremeyen_arac": r["giremeyen_arac"]})
        pd.DataFrame(evals).to_csv(eval_path, index=False)
        log(f"DEĞERLENDİRME bölüm {ep_done:3d}: ödül={r['toplam_odul']:9.2f} "
            f"ort_toplam_bekleme={r['ort_toplam_bekleme_sn']:7.2f} sn")

    if start_ep == 0 and not evals:
        do_eval(0)  # eğitimsiz başlangıç noktası

    t_all = time.perf_counter()
    for ep in range(start_ep, episodes):
        tseed = config.TRAIN_SEEDS[ep % len(config.TRAIN_SEEDS)]
        agent.training = True
        if algo == "qlearning":  # DQN'de ε adım başına ajanın içinde azalır
            agent.epsilon = linear_epsilon(ep, episodes, decay_frac=config.QL_EPS_DECAY_FRAC)
        eps_start = agent.epsilon
        row = run_episode(agent, seed=tseed, reward=reward, save=False, tag="egitim")
        extra = {"ziyaret_orani": round(agent.visited_ratio(), 4)} if algo == "qlearning" else {}
        curve.append({"bolum": ep, "trafik_tohumu": tseed, "epsilon_bas": round(eps_start, 4),
                      "epsilon_son": round(agent.epsilon, 4), **extra,
                      "toplam_odul": row["toplam_odul"], "ort_toplam_bekleme_sn": row["ort_toplam_bekleme_sn"],
                      "ort_duran_arac": row["ort_duran_arac"], "gecen_arac": row["gecen_arac"],
                      "giremeyen_arac": row["giremeyen_arac"], "sure_sn": row["sure_sn"]})
        log(f"bölüm {ep:3d} trafik tohumu {tseed:2d} ε={eps_start:.3f}->{agent.epsilon:.3f} "
            f"ödül={row['toplam_odul']:9.2f} " + (f"ziyaret={extra['ziyaret_orani']:.3f} " if extra else "") +
            f"ort_toplam_bekleme={row['ort_toplam_bekleme_sn']:7.2f} sn ({row['sure_sn']} sn)")
        pd.DataFrame(curve).to_csv(curve_path, index=False)
        if (ep + 1) % config.RL_EVAL_EVERY == 0 or ep + 1 == episodes:
            do_eval(ep + 1)
        if (ep + 1) % CHECKPOINT_EVERY == 0 or ep + 1 == episodes:
            agent.save(mpath)
            state_path.write_text(json.dumps({
                "bolum": ep + 1, "toplam_bolum": episodes, "odul": reward, "algo": algo, "egitim_tohumu": seed,
                "tarih": datetime.now().isoformat(timespec="seconds"), "git_commit": git_commit(),
                "parametreler": agent.params(),
                "sure_dk": round((time.perf_counter() - t_all) / 60, 1),
            }, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"BİTTİ: {(time.perf_counter() - t_all) / 60:.1f} dk")
    return tag


def _safe_job(args):
    """Bir model hata verirse diğerleri devam etsin; hata loglanır."""
    try:
        return train(*args)
    except Exception as e:  # noqa: BLE001
        import traceback
        msg = f"HATA {args[:3]}: {e!r}\n{traceback.format_exc()}"
        logs = config.RESULTS_DIR / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        with open(logs / "train_rl_hatalar.log", "a", encoding="utf-8") as f:
            f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}\n")
        print(msg, flush=True)
        return f"HATA {args[:3]}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="all", choices=ALGOS + ["all"])
    ap.add_argument("--reward", default="all", choices=config.RL_REWARDS + ["all"])
    ap.add_argument("--tohum", default="all", help="ajan tohumu (0,1,2) ya da all")
    ap.add_argument("--episodes", type=int, default=config.RL_EPISODES)
    ap.add_argument("--processes", type=int, default=config.N_PROCESSES)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    algos = ALGOS if args.algo == "all" else [args.algo]
    rewards = config.RL_REWARDS if args.reward == "all" else [args.reward]
    seeds = config.RL_AGENT_SEEDS if args.tohum == "all" else [int(x) for x in args.tohum.split(",")]
    episodes = 2 if args.smoke else args.episodes
    jobs = [(a, r, s, episodes, args.resume, args.smoke) for a in algos for r in rewards for s in seeds]
    if len(jobs) == 1:
        train(*jobs[0])
    else:
        with Pool(min(len(jobs), args.processes)) as pool:
            for tag in pool.imap_unordered(_safe_job, jobs):
                print(f"iş bitti: {tag}", flush=True)

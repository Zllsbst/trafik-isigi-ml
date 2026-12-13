"""Bütün yöntemleri bütün senaryolarda test tohumlarıyla (101–110) koşturur.

Eğitilmiş modeller results/models altında olmalı (GA: ga_best.json, Q-Learning: qlearning_<odul>.npz,
DQN: dqn_<odul>.pt). Bulunamayan model atlanır ve ekrana yazılır.
Test sırasında öğrenme kapalıdır (ε = 0, learn çağrısı bir şey yapmaz).

Çalıştırma (proje kökünden):
    .\\.venv\\Scripts\\python.exe src\\test_all.py                       # her şey
    .\\.venv\\Scripts\\python.exe src\\test_all.py --methods qlearning dqn --scenarios S0_normal
Çıktı: results/runs/*.json, results/timeseries/*.csv, results/summary_all.csv
"""
import argparse
import json
import time

import config
from runner import collect_summary, run_many

METHODS = ["sabit", "kural", "ga", "qlearning", "dqn"]


def build_controllers(methods):
    """[(kontrolcü, ödül adı), ...]"""
    out = []
    if "sabit" in methods:
        from agents.fixed_time import FixedTimeController
        out.append((FixedTimeController(), "-"))
    if "kural" in methods:
        from agents.rule_based import RuleBasedController
        out.append((RuleBasedController(), "-"))
    if "ga" in methods:
        p = config.MODELS_DIR / "ga_best.json"
        if p.exists():
            from agents.ga import GAFixedController
            out.append((GAFixedController(json.loads(p.read_text(encoding="utf-8"))["en_iyi_birey"]), "-"))
        else:
            print("ATLANDI: GA modeli yok", p)
    for algo in ("qlearning", "dqn"):
        if algo not in methods:
            continue
        for reward in config.RL_REWARDS:
            ext = ".npz" if algo == "qlearning" else ".pt"
            p = config.MODELS_DIR / f"{algo}_{reward}{ext}"
            if not p.exists():
                print("ATLANDI: model yok", p)
                continue
            if algo == "qlearning":
                from agents.qlearning import QLearningAgent
                agent = QLearningAgent()
            else:
                from agents.dqn import DQNAgent
                agent = DQNAgent()
            agent.load(p)
            agent.training, agent.epsilon = False, 0.0
            if hasattr(agent, "buffer"):
                agent.buffer.clear()  # testte gerekmez; süreçlere taşınan veriyi küçültür
            out.append((agent, reward))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--scenarios", nargs="+", default=list(config.SCENARIOS), choices=list(config.SCENARIOS))
    ap.add_argument("--seeds", nargs="+", type=int, default=config.TEST_SEEDS)
    args = ap.parse_args()

    controllers = build_controllers(args.methods)
    jobs = [(c, {"seed": s, "scenario": sc, "reward": r})
            for c, r in controllers for sc in args.scenarios for s in args.seeds]
    print(f"{len(jobs)} koşu ({len(controllers)} yöntem/ödül × {len(args.scenarios)} senaryo × "
          f"{len(args.seeds)} tohum), tahmini ~{len(jobs) / 0.28 / 60:.0f} dk")
    t0 = time.perf_counter()
    run_many(jobs)
    df = collect_summary()
    print(f"bitti: {(time.perf_counter() - t0) / 60:.1f} dk")
    print(df.groupby(["senaryo", "yontem", "odul"])["ort_toplam_bekleme_sn"].agg(["mean", "std", "count"]).round(2))

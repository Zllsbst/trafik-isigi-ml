"""Genetik Algoritma: sabit ışık programının yeşil sürelerini optimize eder (NumPy ile sıfırdan).

Fikir: Işık yine sabit zamanlı çalışır, ama yeşil süreleri elle değil GA ile seçilir.
  Birey (kromozom) = her yeşil fazın süresi, örn. [33, 6, 33, 6] sn.
  Uygunluk          = o programla ortalama toplam bekleme (sn), birkaç eğitim tohumunun ortalaması.
                      Küçük olan daha iyi.
Her nesilde: en iyiler aynen kalır (elitizm), diğerleri turnuva ile seçilen iki ebeveynin
gen gen karıştırılması (çaprazlama) ve küçük rastgele değişikliklerle (mutasyon) üretilir.

Kavşaktan bağımsız: kromozom uzunluğu = ağ dosyasındaki yeşil faz sayısı.
"""
from __future__ import annotations

import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


# ----------------------------------------------------------------------------
# Işık programını okuma / yazma
# ----------------------------------------------------------------------------
def is_green(state: str) -> bool:
    """SUMO-RL ile aynı tanım: sarı içermeyen ve tamamen kırmızı olmayan faz = yeşil faz."""
    return "y" not in state and (state.count("r") + state.count("s") != len(state))


def read_green_durations(net_file: Path, ts_id: str) -> list[int]:
    """Ağ dosyasındaki programın yeşil faz sürelerini sırayla döndürür (ör. [33, 6, 33, 6])."""
    for tl in ET.parse(net_file).getroot().iter("tlLogic"):
        if tl.get("id") == ts_id:
            return [int(float(p.get("duration"))) for p in tl.iter("phase") if is_green(p.get("state"))]
    raise ValueError(f"{ts_id} id'li ışık ağ dosyasında yok")


class GAFixedController:
    """Verilen yeşil sürelerle sabit zamanlı çalışan kontrolcü (runner arayüzüne uyar)."""

    fixed_ts = True

    def __init__(self, durations, name: str = "genetik_algoritma"):
        self.durations = [int(d) for d in durations]
        self.name = name

    def params(self):
        return {"yesil_sureler_sn": self.durations}

    def reset(self, env):
        """Koşu başında ışığın programındaki yeşil süreleri değiştir (sarılar aynen kalır)."""
        ts_id = env.ts_ids[0]
        tls = env.sumo.trafficlight
        logic = tls.getAllProgramLogics(ts_id)[0]
        greens = [p for p in logic.phases if is_green(p.state)]
        assert len(greens) == len(self.durations), "kromozom uzunluğu yeşil faz sayısına eşit olmalı"
        for p, d in zip(greens, self.durations):
            p.duration = p.minDur = p.maxDur = d
        tls.setProgramLogic(ts_id, logic)
        tls.setPhase(ts_id, 0)  # programı baştan, yeni sürelerle başlat

    def act(self, obs, env):
        return 0  # kullanılmaz (fixed_ts=True)


# ----------------------------------------------------------------------------
# Genetik algoritma
# ----------------------------------------------------------------------------
class GeneticAlgorithm:
    """Yeşil süreleri arayan genetik algoritma. Girdi: uygunluk fonksiyonu; çıktı: en iyi birey ve uygunluğu."""
    def __init__(self, n_genes, low=5, high=60, pop_size=20, generations=30,
                 tournament=3, crossover_rate=0.9, mutation_rate=0.2, mutation_step=5,
                 elitism=2, seed=0, initial=None):
        self.n_genes = n_genes
        self.low, self.high = low, high            # yeşil süre alt / üst sınırı (sn)
        self.pop_size = pop_size
        self.generations = generations
        self.tournament = tournament              # turnuvaya katılan birey sayısı
        self.crossover_rate = crossover_rate      # çaprazlama olasılığı
        self.mutation_rate = mutation_rate        # her genin mutasyona uğrama olasılığı
        self.mutation_step = mutation_step        # mutasyonda en fazla ± kaç sn
        self.elitism = elitism                    # doğrudan sonraki nesle geçen en iyi birey sayısı
        self.rng = np.random.default_rng(seed)
        # başlangıç popülasyonuna konacak bireyler (mevcut sabit program, Webster programı)
        self.initial = [] if initial is None else [list(x) for x in initial]

        self.cache: dict[tuple, float] = {}       # aynı birey iki kez simüle edilmesin
        self.history: list[dict] = []             # nesil başına en iyi / ortalama uygunluk
        self.population: np.ndarray | None = None
        self.generation = 0

    def params(self):
        return {k: getattr(self, k) for k in ["n_genes", "low", "high", "pop_size", "generations",
                                                "tournament", "crossover_rate", "mutation_rate",
                                                "mutation_step", "elitism"]}

    # --- operatörler ---
    def random_population(self):
        pop = self.rng.integers(self.low, self.high + 1, size=(self.pop_size, self.n_genes))
        for i, ind in enumerate(self.initial[:self.pop_size]):
            pop[i] = np.clip(ind, self.low, self.high)
        return pop

    def select(self, pop, fit):
        """Turnuva seçimi: rastgele birkaç birey al, en iyisini (en düşük bekleme) seç."""
        idx = self.rng.choice(len(pop), size=self.tournament, replace=False)
        return pop[idx[np.argmin(fit[idx])]]

    def crossover(self, a, b):
        """Gen bazlı (uniform) çaprazlama: her gen yazı-tura ile ebeveynlerden birinden gelir."""
        if self.rng.random() > self.crossover_rate:
            return a.copy()
        mask = self.rng.random(self.n_genes) < 0.5
        return np.where(mask, a, b)

    def mutate(self, x):
        """Her gen %mutation_rate olasılıkla ±1..mutation_step sn değişir, sınırlar içinde kalır."""
        x = x.copy()
        for i in range(self.n_genes):
            if self.rng.random() < self.mutation_rate:
                step = self.rng.integers(1, self.mutation_step + 1) * self.rng.choice([-1, 1])
                x[i] = np.clip(x[i] + step, self.low, self.high)
        return x

    def next_generation(self, pop, fit):
        """Elitizm + turnuva seçimi + gen bazlı çaprazlama + mutasyonla yeni nesli üretir."""
        order = np.argsort(fit)
        children = [pop[i].copy() for i in order[:self.elitism]]   # elitizm
        while len(children) < self.pop_size:
            child = self.crossover(self.select(pop, fit), self.select(pop, fit))
            children.append(self.mutate(child))
        return np.array(children)

    # --- değerlendirme ---
    def evaluate(self, pop, fitness_fn):
        """Önbellekte olmayan bireyleri fitness_fn ile (paralel) değerlendirir."""
        new = list({tuple(int(g) for g in ind) for ind in pop} - self.cache.keys())
        if new:
            for ind, f in zip(new, fitness_fn(new)):
                self.cache[ind] = f
        return np.array([self.cache[tuple(int(g) for g in ind)] for ind in pop])

    # --- checkpoint ---
    def save(self, path: Path):
        """GA durumunu (nesil, popülasyon, önbellek, geçmiş, rastgele sayı durumu) JSON'a yazar."""
        state = {
            "generation": self.generation,
            "population": self.population.tolist(),
            "cache": [[list(k), v] for k, v in self.cache.items()],
            "history": self.history,
            "rng": self.rng.bit_generator.state,
            "params": self.params(),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state), encoding="utf-8")
        tmp.replace(path)  # yarıda kesilirse eski checkpoint bozulmasın

    def load(self, path: Path):
        """save() ile yazılan GA durumunu geri yükler (--resume)."""
        state = json.loads(path.read_text(encoding="utf-8"))
        self.generation = state["generation"]
        self.population = np.array(state["population"])
        self.cache = {tuple(k): v for k, v in state["cache"]}
        self.history = state["history"]
        self.rng.bit_generator.state = state["rng"]

    # --- ana döngü ---
    def run(self, fitness_fn, checkpoint: Path | None = None, log=print, history_csv: Path | None = None):
        """Bütün nesilleri koşturur; her nesilden sonra checkpoint ve yakınsama kaydı yazar. Çıktı: (en iyi birey, uygunluk)."""
        if self.population is None:
            self.population = self.random_population()
        while self.generation < self.generations:
            t0 = time.perf_counter()
            fit = self.evaluate(self.population, fitness_fn)
            best = int(np.argmin(fit))
            self.history.append({
                "nesil": self.generation,
                "en_iyi": float(fit[best]),
                "ortalama": float(fit.mean()),
                "en_iyi_birey": [int(g) for g in self.population[best]],
                "sure_sn": round(time.perf_counter() - t0, 1),
            })
            log(f"nesil {self.generation + 1:3d}/{self.generations}  en iyi {fit[best]:8.2f}  ort {fit.mean():8.2f}  "
                f"birey {self.population[best].tolist()}  ({self.history[-1]['sure_sn']} sn)")
            self.population = self.next_generation(self.population, fit)
            self.generation += 1
            if checkpoint:
                self.save(checkpoint)
            if history_csv:  # yakınsama kaydı her nesilde güncellenir
                import pandas as pd
                pd.DataFrame(self.history).to_csv(history_csv, index=False)
        best_ind = min(self.cache, key=self.cache.get)
        return list(best_ind), self.cache[best_ind]

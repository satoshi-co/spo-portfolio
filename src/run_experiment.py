"""全条件を回して results/results.csv に保存する（リポジトリのルートで実行）。

  python -m src.run_experiment            # 本実験: 次数5 × ノイズ3 × 学習件数2 × 10シード（数時間）
  python -m src.run_experiment --quick    # 動作確認（小さい条件・2シード、約1分）

保存済みの条件はスキップするので、途中で止めても続きから再開できる。
"""
import argparse
import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from data.synthetic import make_split
from .methods import METHODS
from .metrics import normalized_regret
from .solver import ShortestPath, optimal_paths

DEGREES = [1, 2, 4, 6, 8]
NOISES = [0, 0.25, 0.5]
N_TRAINS = [100, 1000]


def prepare(sp, deg, noise, n_train, seed):
    """データを作り、各分割の最適経路も計算して添える。"""
    d = make_split(deg, noise, n_train, seed)
    for key in ("tr", "va", "te"):
        d["W_" + key] = optimal_paths(sp, d["C_" + key])
    return d


def run_one(job, methods=None):
    """1条件 × 1シード。選んだ手法を同じデータで評価して、行のリストを返す。"""
    deg, noise, n, seed = job
    sp = ShortestPath()
    d = prepare(sp, deg, noise, n, seed)
    rows = []
    for name in methods or METHODS:
        predict, info = METHODS[name](sp, d)
        rows.append(dict(degree=deg, noise=noise, n_train=n, seed=seed, method=name,
                         val_regret=normalized_regret(sp, predict(d["X_va"]), d["C_va"], d["W_va"]),
                         test_regret=normalized_regret(sp, predict(d["X_te"]), d["C_te"], d["W_te"]),
                         hyper=str(info)))
    return rows


def run_jobs(jobs, methods=None, workers=1):
    """jobs を（並列で）実行し、(job, rows) を順に返す。"""
    if workers <= 1:
        for job in jobs:
            yield job, run_one(job, methods)
    else:
        with ProcessPoolExecutor(workers) as ex:
            yield from zip(jobs, ex.map(run_one, jobs, itertools.repeat(methods)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    degs, noises, ns, seeds = (DEGREES, NOISES, N_TRAINS, a.seeds) if not a.quick else ([2, 6], [0.5], [100], 2)
    out = "results/results_quick.csv" if a.quick else "results/results.csv"

    jobs = list(itertools.product(degs, noises, ns, range(seeds)))
    done = set()
    if os.path.exists(out):
        old = pd.read_csv(out)
        done = set(zip(old.degree, old.noise, old.n_train, old.seed))
    jobs = [j for j in jobs if j not in done]
    print(f"{len(jobs)} 件を実行（スキップ {len(done)} 件）")
    for i, (job, rows) in enumerate(run_jobs(jobs, workers=a.workers), 1):
        pd.DataFrame(rows).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
        print(f"[{i}/{len(jobs)}] {job}", flush=True)


if __name__ == "__main__":
    main()

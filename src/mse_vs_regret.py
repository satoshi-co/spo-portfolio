"""「二乗誤差が小さいのに損をする」例: 同じデータで各手法のテスト二乗誤差とリグレットを並べる。
python -m src.mse_vs_regret  （次数8・ノイズ0.5・100件、5シード平均）→ results/mse_vs_regret.csv"""
import numpy as np
import pandas as pd

from .methods import METHODS
from .metrics import normalized_regret
from .run_experiment import prepare
from .solver import ShortestPath

DEG, NOISE, N, SEEDS = 8, 0.5, 100, range(5)


def main():
    sp = ShortestPath()
    rows = []
    for seed in SEEDS:
        d = prepare(sp, DEG, NOISE, N, seed)  # run_experiment と同じデータ
        for name, train in METHODS.items():
            f, _ = train(sp, d)
            C_hat = f(d["X_te"])
            rows.append(dict(method=name, test_mse=np.mean((C_hat - d["C_te"]) ** 2),
                             test_regret=normalized_regret(sp, C_hat, d["C_te"], d["W_te"])))
    out = pd.DataFrame(rows).groupby("method").mean()
    out.to_csv("results/mse_vs_regret.csv")
    print(out.round(4).to_string())


if __name__ == "__main__":
    main()

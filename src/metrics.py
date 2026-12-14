"""評価指標: 正規化リグレット。"""
import numpy as np

from .solver import optimal_paths


def normalized_regret(sp, C_hat, C, W_best=None):
    """Σ(予測で選んだ経路の真のコスト − 最適コスト) / Σ最適コスト

    C_hat: 予測コスト (n, D)、C: 真のコスト (n, D)、W_best: 最適経路 (n, D)（省略すると計算する）。
    予測が悪くても「選ばれる経路が最適なら」リグレットは0になる。
    """
    if W_best is None:
        W_best = optimal_paths(sp, C)
    total_regret = total_best = 0.0
    for c_hat, c, w_best in zip(C_hat, C, W_best):
        w_hat = sp.solve(c_hat)  # 予測を信じて選んだ経路
        total_regret += c @ w_hat - c @ w_best
        total_best += c @ w_best
    return total_regret / total_best

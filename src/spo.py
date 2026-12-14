"""線形モデルの学習: MSE（最小二乗）と SPO+。

予測コストは C_hat = X @ B.T （X: (n, P+1) 切片付き、B: (D, P+1)）。
参考: Elmachtoub & Grigas (2022), "Smart 'Predict, then Optimize'", Management Science.
"""
import numpy as np

from .solver import optimal_paths


def fit_mse(X, C):
    """二乗誤差を最小にする B (D, P+1)。"""
    B_T = np.linalg.lstsq(X, C, rcond=None)[0]  # X @ B_T ≈ C を解く
    return B_T.T


def spo_plus(sp, c_hat, c, w_best=None):
    """1サンプルの SPO+ 損失と、c_hat に関する劣勾配: (loss, grad)。
    w_best（真のコストでの最適経路）は事前計算して渡すと速い。"""
    if w_best is None:
        w_best = sp.solve(c)
    w_tilde = sp.solve(2 * c_hat - c)  # コスト 2*c_hat − c での最短経路
    loss = (c - 2 * c_hat) @ w_tilde + 2 * c_hat @ w_best - c @ w_best
    grad = 2 * (w_best - w_tilde)
    return loss, grad


def fit_spo(sp, X, C, B_init, epochs=30, lr=0.003, batch=10, seed=0, W_best=None):
    """SPO+ 損失をミニバッチ劣勾配法（Adam）で最小化して B を返す。MSEの解から出発する。"""
    rng = np.random.default_rng(seed)
    if W_best is None:
        W_best = optimal_paths(sp, C)
    B = B_init.copy()
    m = v = 0  # Adam の1次・2次モーメント
    t = 0
    for _ in range(epochs):
        order = rng.permutation(len(X))
        for k in range(0, len(X), batch):
            idx = order[k:k + batch]
            G = np.zeros_like(B)
            for i in idx:
                _, grad = spo_plus(sp, B @ X[i], C[i], W_best[i])
                G += np.outer(grad, X[i]) / len(idx)  # B についての勾配
            t += 1
            m = 0.9 * m + 0.1 * G
            v = 0.999 * v + 0.001 * G ** 2
            step = (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
            B = B - lr * step  # 損失を減らす向きに進む
    return B

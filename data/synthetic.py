"""合成データの生成（外部データは使わない）。

特徴量 X ~ N(0, I)、辺ごとのコストは  C = ((X B_true^T / sqrt(P) + 3)^deg + 1) / 3.5^deg × ノイズ。
deg（次数）が大きいほど、線形モデルでは表せない非線形なデータになる。
"""
import numpy as np

from src.solver import D

P = 5  # 特徴量の次元


def make_data(n, deg, B_true, rng, noise=0.5):
    X = rng.standard_normal((n, P))
    C = ((X @ B_true.T / np.sqrt(P) + 3) ** deg + 1) / 3.5 ** deg
    C *= rng.uniform(1 - noise, 1 + noise, C.shape)
    return X, C


def add_intercept(X):
    return np.hstack([X, np.ones((len(X), 1))])


def make_split(deg, noise, n_train, seed, n_val=200, n_test=1000):
    """学習・検証・テストに分けた1組のデータ。条件とシードから完全に再現できる。
    検証は学習率などの選択、テストは最後の評価だけに使う。"""
    rng = np.random.default_rng([seed, deg, int(noise * 100), n_train])
    B_true = rng.binomial(1, 0.5, (D, P))
    d = {}
    for key, size in [("tr", n_train), ("va", n_val), ("te", n_test)]:
        X, C = make_data(size, deg, B_true, rng, noise)
        d["X_" + key], d["C_" + key] = add_intercept(X), C
    return d

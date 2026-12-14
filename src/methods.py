"""比較する4手法。どれも「X から予測コスト (n, D) を返す関数」と、選んだハイパーパラメータを返す。
学習率などの選択は検証データのリグレットで行い、テストデータは使わない。"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor

from .metrics import normalized_regret
from .spo import fit_mse, fit_spo

EPS = 1e-3  # 対数を取る前にコストをこの値以上に切り上げる（次数1では負になりうるため）


def _linear(B):
    return lambda X: X @ B.T


def _select(sp, d, candidates):
    """candidates: {名前: predict関数} のうち、検証データのリグレットが最小のものを選ぶ。"""
    scores = {k: normalized_regret(sp, f(d["X_va"]), d["C_va"], d["W_va"]) for k, f in candidates.items()}
    best = min(scores, key=scores.get)
    return candidates[best], best


def train_mse(sp, d):
    """二乗誤差を最小化する線形回帰（two-stage: 予測してから最適化）。"""
    return _linear(fit_mse(d["X_tr"], d["C_tr"])), {}


def train_logmse(sp, d):
    """log(コスト) を線形回帰し、予測は exp で戻す。"""
    B = fit_mse(d["X_tr"], np.log(np.maximum(d["C_tr"], EPS)))
    return (lambda X: np.exp(X @ B.T)), {}


def train_rf(sp, d, leaves=(1, 5, 20), seed=0):
    """ランダムフォレスト（40辺を同時に予測）。葉の最小サイズを検証データで選ぶ。"""
    cands = {}
    for leaf in leaves:
        rf = RandomForestRegressor(n_estimators=100, min_samples_leaf=leaf, n_jobs=1, random_state=seed)
        rf.fit(d["X_tr"][:, :-1], d["C_tr"])  # 切片列は不要
        cands[leaf] = (lambda X, rf=rf: rf.predict(X[:, :-1]))
    f, leaf = _select(sp, d, cands)
    return f, {"min_samples_leaf": leaf}


def train_spo(sp, d, lrs=(0.001, 0.003, 0.01), seed=0):
    """MSE の解から出発して SPO+ を最小化。学習率を検証データで選ぶ。"""
    B0 = fit_mse(d["X_tr"], d["C_tr"])
    epochs = 30 if len(d["X_tr"]) <= 200 else 10  # 件数が増えても更新回数が増えすぎないようにする
    cands = {lr: _linear(fit_spo(sp, d["X_tr"], d["C_tr"], B0, epochs=epochs, lr=lr, seed=seed, W_best=d["W_tr"]))
             for lr in lrs}
    f, lr = _select(sp, d, cands)
    return f, {"lr": lr}


METHODS = {"MSE": train_mse, "LogMSE": train_logmse, "RF": train_rf, "SPO+": train_spo}

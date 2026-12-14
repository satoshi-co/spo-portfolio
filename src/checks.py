"""実装の自己チェック（リポジトリのルートで python -m src.checks）。"""
import numpy as np

from data.synthetic import P, add_intercept, make_data
from .metrics import normalized_regret
from .solver import D, EDGES, N, ShortestPath
from .spo import fit_mse, fit_spo, spo_plus


def main():
    rng = np.random.default_rng(0)
    sp = ShortestPath()

    for _ in range(20):  # 1) solve が動的計画法の最短経路と一致する
        c = rng.uniform(0, 1, D)
        dp = np.full(N * N, np.inf); dp[0] = 0
        for (u, v), ce in sorted(zip(EDGES, c)):
            dp[v] = min(dp[v], dp[u] + ce)
        w = sp.solve(c)
        assert np.isclose(c @ w, dp[-1]) and np.isclose(w.sum(), 2 * (N - 1)), "solve が最短経路になっていない"
    print("OK 1: solve")

    B_true = rng.binomial(1, 0.5, (D, P))
    X, C = make_data(100, 4, B_true, rng)
    Xt, Ct = make_data(1000, 4, B_true, rng)
    X, Xt = add_intercept(X), add_intercept(Xt)

    B_mse = fit_mse(X, C)  # 2) 正規方程式を満たす
    assert B_mse.shape == (D, P + 1)
    assert np.allclose(X.T @ (X @ B_mse.T - C), 0, atol=1e-6), "最小二乗解になっていない"
    print("OK 2: fit_mse")

    r_mse = normalized_regret(sp, Xt @ B_mse.T, Ct)  # 3) リグレットは 0〜1
    assert 0 <= r_mse < 1
    print(f"OK 3: MSE のリグレット = {r_mse:.4f}")

    for _ in range(20):  # 4) SPO+ はリグレットの上界で、劣勾配の不等式を満たす
        c, c_hat = rng.uniform(0.1, 1, D), rng.uniform(0.1, 1, D)
        loss, g = spo_plus(sp, c_hat, c)
        true_regret = c @ sp.solve(c_hat) - c @ sp.solve(c)
        assert loss >= true_regret - 1e-8, "SPO+ はリグレットの上界のはず"
        other = rng.uniform(0.1, 1, D)
        assert spo_plus(sp, other, c)[0] >= loss + g @ (other - c_hat) - 1e-8, "劣勾配が違う"
    print("OK 4: spo_plus")

    B_spo = fit_spo(sp, X, C, B_mse)
    print(f"OK 5: SPO+ のリグレット = {normalized_regret(sp, Xt @ B_spo.T, Ct):.4f} (MSE {r_mse:.4f})")


if __name__ == "__main__":
    main()

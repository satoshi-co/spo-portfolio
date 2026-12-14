"""results.csv から図を作る（リポジトリのルートで python -m src.plot）。
fig_main.png     : two-stage(MSE) と SPO+ の比較（README の図）
fig_all_methods.png : 4手法すべて"""
import sys

import matplotlib.pyplot as plt
import pandas as pd

COLORS = {"MSE": "#1f77b4", "LogMSE": "#ff7f0e", "RF": "#2ca02c", "SPO+": "#d62728"}
LABELS = {"MSE": "two-stage (MSE)", "LogMSE": "log-MSE", "RF": "random forest", "SPO+": "SPO+"}


def plot_regret(df, methods, path=None):
    """条件（ノイズ×学習件数）ごとのパネルに、次数ごとの正規化リグレット（シード平均±標準偏差）を描く。"""
    noises, ns = sorted(df.noise.unique()), sorted(df.n_train.unique())
    fig, axes = plt.subplots(len(ns), len(noises), figsize=(4 * len(noises), 3.2 * len(ns)),
                             sharey=True, squeeze=False)
    for i, n in enumerate(ns):
        for j, z in enumerate(noises):
            ax = axes[i, j]
            for m in methods:
                g = df[(df.n_train == n) & (df.noise == z) & (df.method == m)].groupby("degree").test_regret
                ax.errorbar(g.mean().index, g.mean(), g.std(), marker="o", capsize=3,
                            color=COLORS[m], label=LABELS[m])
            ax.set_title(f"train n={n}, noise={z}")
            ax.set_xlabel("degree (non-linearity)")
            ax.set_ylabel("normalized regret (test)")
    axes[0, 0].legend()
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


if __name__ == "__main__":
    df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "results/results.csv")
    plot_regret(df, ["MSE", "SPO+"], "results/fig_main.png")
    plot_regret(df, [m for m in COLORS if m in df.method.unique()], "results/fig_all_methods.png")

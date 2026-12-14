"""5x5グリッドの最短経路を線形計画（LP）で解く。

左上から右下へ、右か下にだけ進む。辺ごとの変数 w_e (0〜1) が「辺を通る量」で、
各ノードで「出る量 − 入る量」が (始点 +1, 終点 −1, ほか 0) になる流量保存の制約を置く。
この制約は整数性を持つので、LPを解くだけで 0/1 の経路が得られる。
"""
import gurobipy as gp
import numpy as np
from gurobipy import GRB

N = 5  # 5x5 ノード
EDGES = [(i * N + j, i * N + j + 1) for i in range(N) for j in range(N - 1)] + \
        [(i * N + j, (i + 1) * N + j) for i in range(N - 1) for j in range(N)]
D = len(EDGES)  # 辺の数 = 40


class ShortestPath:
    def __init__(self):
        self.model = gp.Model()
        self.model.Params.OutputFlag = 0
        self.w = self.model.addMVar(D, lb=0, ub=1)  # 辺ごとの変数
        A = np.zeros((N * N, D))  # 行=ノード、列=辺
        for e, (u, v) in enumerate(EDGES):
            A[u, e] = 1   # 辺eはuから出る
            A[v, e] = -1  # 辺eはvに入る
        b = np.zeros(N * N)
        b[0], b[-1] = 1, -1  # 始点と終点
        self.model.addConstr(A @ self.w == b)

    def solve(self, c):
        """コスト c (40,) の最短経路を 0/1 ベクトル (40,) で返す。"""
        self.w.Obj = c  # コストだけ差し替える（制約は使い回し）
        self.model.optimize()
        return np.round(self.w.X)


def optimal_paths(sp, C):
    """各行のコストでの最適経路 (n, D)。何度も使うので1回だけ計算して使い回す。"""
    return np.array([sp.solve(c) for c in C])

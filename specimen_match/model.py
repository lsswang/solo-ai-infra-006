"""FP64 双编码器模型与解析梯度。

结构（图、文对称）::

    h = tanh(W x + b)          # W: (d_h, d_x), b: (d_h,)
    logits = (H_img @ H_txt.T) / tau

所有运算一律 ``dtype=np.float64``。梯度由 :mod:`specimen_match.engine`
按解析公式显式累积，不依赖任何自动微分，从而保证单进程与跨进程
（不同归约顺序、不同微段切分）在相同输入下数学等价。

运行合同（交付者与独立参考实现共同遵守）：

* 配对目标：同柜内已确认配对为唯一正例，其余**有效**标本与有效说明
  作为竞争候选，双向对称 InfoNCE（图找文 + 文找图，各取行均值后平均）。
* 初始模型：Glorot 均匀初始化（种子固定），零偏置，tau=0.07。
* 更新口径：普通 SGD，lr=0.05，无权重衰减、无动量；逻辑更新 = 一个柜
  的完整有效候选范围，更新前同一权重、更新后权重必须一致。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TAU: float = 0.07
LR: float = 0.05
HIDDEN_DIM: int = 32


@dataclass(frozen=True)
class Params:
    """两侧编码器的全部可训练参数（FP64）。"""

    Wi: np.ndarray
    bi: np.ndarray
    Wt: np.ndarray
    bt: np.ndarray
    tau: float = TAU

    def copy(self) -> "Params":
        return Params(
            self.Wi.copy(), self.bi.copy(),
            self.Wt.copy(), self.bt.copy(), self.tau,
        )

    def to_bytes(self) -> int:
        """参数在进程间实际交换时的字节数（FP64 原生字节）。"""
        return sum(a.nbytes for a in (self.Wi, self.bi, self.Wt, self.bt))

    def max_abs_diff(self, other: "Params") -> float:
        return float(
            max(
                np.max(np.abs(self.Wi - other.Wi)),
                np.max(np.abs(self.bi - other.bi)),
                np.max(np.abs(self.Wt - other.Wt)),
                np.max(np.abs(self.bt - other.bt)),
            )
        )


def init_params(img_dim: int, txt_dim: int, seed: int = 20261209) -> Params:
    """固定种子的 Glorot 均匀初始化，偏置置零，两侧独立抽样。

    同一种子、同一维度在任意进程中产生位级一致的初始权重，
    这是三口径逐更新对照的起点。
    """
    rng = np.random.default_rng(seed)

    def glorot(fan_in: int) -> np.ndarray:
        bound = np.sqrt(6.0 / (fan_in + HIDDEN_DIM))
        return rng.uniform(-bound, bound, size=(HIDDEN_DIM, fan_in)).astype(np.float64)

    return Params(
        Wi=glorot(img_dim),
        bi=np.zeros(HIDDEN_DIM, dtype=np.float64),
        Wt=glorot(txt_dim),
        bt=np.zeros(HIDDEN_DIM, dtype=np.float64),
        tau=float(TAU),
    )


def encode(x: np.ndarray, W: np.ndarray, b: np.ndarray):
    """单层 tanh 编码器，同时返回隐状态与激活前净输入（反向需要）。

    ``x`` 形状 ``(n, d)``，返回 ``(h (n, d_h), pre (n, d_h))``。
    """
    x = np.asarray(x, dtype=np.float64)
    pre = x @ W.T + b
    return np.tanh(pre), pre


def grad_tanh(pre: np.ndarray, dh: np.ndarray) -> np.ndarray:
    """tanh 局部梯度：dh * (1 - tanh(pre)^2)。"""
    return dh * (1.0 - np.tanh(pre) ** 2)


def sgd_update(params: Params, grads: dict[str, np.ndarray], lr: float = LR) -> Params:
    """确定性 SGD 更新：p <- p - lr * g，返回新参数对象。"""
    return Params(
        Wi=params.Wi - lr * grads["Wi"],
        bi=params.bi - lr * grads["bi"],
        Wt=params.Wt - lr * grads["Wt"],
        bt=params.bt - lr * grads["bt"],
        tau=params.tau,
    )


def zero_grads(params: Params) -> dict[str, np.ndarray]:
    return {
        "Wi": np.zeros_like(params.Wi),
        "bi": np.zeros_like(params.bi),
        "Wt": np.zeros_like(params.Wt),
        "bt": np.zeros_like(params.bt),
    }

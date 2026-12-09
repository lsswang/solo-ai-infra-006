"""三种执行口径共用的损失、解析梯度与更新数学。

数学约定（与独立参考实现逐公式一致）
====================================

设柜内有效标本（图）特征 ``X_i`` 共 n 行、有效说明（文）特征 ``X_t``
共 m 行，已确认配对集合 P，|P| = k::

    H_i = tanh(X_i Wi^T + bi)          # (n, d_h)
    H_t = tanh(X_t Wt^T + bt)          # (m, d_h)
    Z   = H_i @ H_t.T / tau            # (n, m) 相似度（logits）

图找文：对每个配对 (i, j)，在第 i 行全部 m 个有效说明上做 softmax；
文找图：对每个配对 (i, j)，在第 j 列全部 n 个有效标本上做 softmax。

    L = 1/2 * ( mean_P -log softmax_row(i)[j]
              + mean_P -log softmax_col(j)[i] )

softmax 统一减去该行/列最大值，FP64 下数值稳定。竞争候选始终是**整柜
完整有效范围**：未配对的有效标本/说明只进入分母，不产生交叉熵项；
因此“尾段少一个有效说明”“首微段只有正例”都不会使计算退化或卡住。

令 R = 行 softmax(Z)，C = 列 softmax(Z)。两个方向的梯度分别落在配对行
与配对列（非对角配对下位置不同，必须分开累积）::

    dZ_row[i, :] = R[i, :] - e_j        （对每个配对 (i,j) 求和）
    dZ_col[:, j] = C[:, j] - e_i
    dZ = (dZ_row + dZ_col) / (2k)

再经 ``dH_i = dZ H_t / tau``、``dH_t = dZ^T H_i / tau`` 与 tanh/线性层
反向得到四组参数梯度。分布式口径下，参数梯度按**候选行归属**切分：
每个工作进程只累积自己负责的标本行/说明行，跨进程求和后与整柜结果
逐元素相同（加法结合律在 FP64 同序归并下由测试以 1e-8 校验）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import Params, encode, grad_tanh, sgd_update


@dataclass
class StepResult:
    """一个逻辑更新（一个柜）的可复核产物。"""

    loss: float
    grads: dict[str, np.ndarray]
    n_img: int
    n_txt: int
    n_pairs: int
    pair_losses: list[float]          # 每个配对的双向平均损失，登记顺序
    logits: np.ndarray                # 质检排名复用同一打分口径
    dpre_i: np.ndarray                # 图侧 tanh 前净输入梯度（全候选行）
    dpre_t: np.ndarray                # 文侧 tanh 前净输入梯度（全候选行）
    exchanged_bytes: int = 0          # 本更新在工作进程间实际交换的字节
    peak_temp_bytes: int = 0          # 本更新观察到的临时数组峰值字节


def _row_softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def _col_softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z, axis=0, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=0, keepdims=True)


def _forward(params: Params, img: np.ndarray, txt: np.ndarray):
    hi, pre_i = encode(img, params.Wi, params.bi)
    ht, pre_t = encode(txt, params.Wt, params.bt)
    z = (hi @ ht.T) / params.tau
    return hi, ht, pre_i, pre_t, z


def scalar_loss(params: Params, img: np.ndarray, txt: np.ndarray,
                pos: np.ndarray) -> float:
    """仅返回标量损失，供有限差分校核解析梯度（独立参考口径）。"""
    pos = np.asarray(pos, dtype=np.int64)
    _, _, _, _, z = _forward(params, img, txt)
    r = _row_softmax(z)
    c = _col_softmax(z)
    k = len(pos)
    if k == 0:
        return 0.0
    li = sum(-np.log(r[i, j]) for i, j in pos) / k
    lt = sum(-np.log(c[i, j]) for i, j in pos) / k
    return float(0.5 * (li + lt))


def cabinet_step(
    params: Params,
    img: np.ndarray,
    txt: np.ndarray,
    pos: np.ndarray,
    img_owner: np.ndarray | None = None,
    txt_owner: np.ndarray | None = None,
    norm_pairs: int | None = None,
) -> StepResult:
    """一个柜的一次完整前向+反向（整柜口径：全候选、全参数梯度）。

    Parameters
    ----------
    img, txt:
        柜内**全部有效**标本/说明特征（行顺序即登记顺序）。
    pos:
        已确认配对 ``(i, j)``，下标针对上面的完整数组。分布式口径下
        传本进程拥有的配对，但 logits/dZ 仍覆盖完整 n×m 候选范围。
    img_owner, txt_owner:
        仅用于 :func:`backward_dpre` 的分片场景；整柜口径忽略。
    norm_pairs:
        损失/dZ 的全局归一化配对数。整柜口径等于本批配对数；微段或
        跨进程口径必须传入**整柜有效配对总数**，保证各分片 dPre 直接
        相加即整柜 dPre（缺省回退为本批配对数）。
    """
    img = np.asarray(img, dtype=np.float64)
    txt = np.asarray(txt, dtype=np.float64)
    pos = np.asarray(pos, dtype=np.int64).reshape(-1, 2)
    n, m = img.shape[0], txt.shape[0]
    k = len(pos)
    norm_k = k if norm_pairs is None else int(norm_pairs)

    hi, ht, pre_i, pre_t, z = _forward(params, img, txt)
    r = _row_softmax(z)
    c = _col_softmax(z)

    if k > 0:
        # 行 softmax（图找文）梯度只落在配对所在行；列 softmax（文找图）
        # 梯度只落在配对所在列。非对角配对时两者位置不同，不能用
        # (R+C-2M) 的稠密式合并——必须按配对分别累积后再取双向平均。
        dz_row = np.zeros_like(z)
        dz_col = np.zeros_like(z)
        pair_losses: list[float] = []
        for i, j in pos:
            li_ij = -np.log(r[i, j])
            lt_ij = -np.log(c[i, j])
            pair_losses.append(float(0.5 * (li_ij + lt_ij)))
            # d 行交叉熵 / d Z[i, :] = R[i, :] - e_j
            dz_row[i, :] += r[i, :]
            dz_row[i, j] -= 1.0
            # d 列交叉熵 / d Z[:, j] = C[:, j] - e_i
            dz_col[:, j] += c[:, j]
            dz_col[i, j] -= 1.0
        # 两个方向各取配对均值，再做双向对称平均；统一按整柜配对数归一化
        dz = 0.5 * (dz_row + dz_col) / norm_k
        loss = float(sum(pair_losses) / k)
    else:
        # 本进程在该柜没有配对（例如另一工作进程全空）：不产生损失项，
        # 但完整候选矩阵仍参与本进程负责行的 dPre 累积。
        dz = np.zeros_like(z)
        pair_losses = []
        loss = 0.0

    dpre_i, dpre_t = backward_dpre(params, hi, ht, pre_i, pre_t, dz)

    # 整柜线性层反向（全候选行）
    dWi = dpre_i.T @ img
    dbi = dpre_i.sum(axis=0)
    dWt = dpre_t.T @ txt
    dbt = dpre_t.sum(axis=0)

    grads = {"Wi": dWi, "bi": dbi, "Wt": dWt, "bt": dbt}
    temp_arrays = (hi, ht, pre_i, pre_t, z, r, c, dz, dpre_i, dpre_t)
    peak_temp = sum(a.nbytes for a in temp_arrays)
    return StepResult(
        loss=loss,
        grads=grads,
        n_img=n,
        n_txt=m,
        n_pairs=k,
        pair_losses=pair_losses,
        logits=z,
        dpre_i=dpre_i,
        dpre_t=dpre_t,
        peak_temp_bytes=int(peak_temp),
    )


def backward_dpre(params: Params, hi: np.ndarray, ht: np.ndarray,
                  pre_i: np.ndarray, pre_t: np.ndarray,
                  dz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """从 dZ 反到两侧 tanh 前净输入梯度（分布式归并就发生在这一层）。

    dZ 对未配对行/列也是稠密非零的（它们在 softmax 分母里），所以
    dPre 的每个候选行都可能含跨进程贡献；工作进程必须先 all-reduce
    完整 dPre，再各自做线性层反向，不能按行掩码各自回传参数梯度。
    """
    dhi = dz @ ht / params.tau
    dht = dz.T @ hi / params.tau
    return grad_tanh(pre_i, dhi), grad_tanh(pre_t, dht)


def linear_backward(params: Params, img: np.ndarray, txt: np.ndarray,
                    dpre_i: np.ndarray, dpre_t: np.ndarray
                    ) -> dict[str, np.ndarray]:
    """归并后的完整 dPre -> 四组参数梯度（每个进程结果一致）。"""
    return {
        "Wi": dpre_i.T @ img,
        "bi": dpre_i.sum(axis=0),
        "Wt": dpre_t.T @ txt,
        "bt": dpre_t.sum(axis=0),
    }


def micro_steps(
    params: Params,
    img: np.ndarray,
    txt: np.ndarray,
    pos: np.ndarray,
    img_owner: np.ndarray,
    txt_owner: np.ndarray,
    micro_segments: int,
    total_pairs: int | None = None,
) -> StepResult:
    """把本进程拥有的配对切成多个微段，逐微段前向/反向并累积梯度。

    每个微段都在**整柜完整有效候选**上计算 softmax 分母（合同要求），
    仅交叉熵项随微段配对变化；微段数不改变数学结果，只改变归约顺序。
    首微段可能恰好只有正例配对——分母仍为全候选，不会卡住。

    ``total_pairs`` 为整柜有效配对总数（跨进程口径下为双方配对数之和），
    所有微段的 dZ 都按它归一化，因此微段 dPre 直接相加等于整柜 dPre；
    线性层反向在 dPre 累积完成后只做一次，归约顺序变化不改变数学结果。
    """
    pos = np.asarray(pos, dtype=np.int64).reshape(-1, 2)
    k = len(pos)
    if k == 0:
        # 该工作进程在本柜全空：零 dPre 占位，仍参与跨进程归并，
        # 整柜其他有效候选通过另一进程改变训练（见 orchestrator 对照）。
        base = cabinet_step(params, img, txt,
                            np.zeros((0, 2), dtype=np.int64),
                            norm_pairs=total_pairs)
        base.exchanged_bytes = 0
        return base

    norm_k = k if total_pairs is None else int(total_pairs)
    segments = np.array_split(np.arange(k), max(1, micro_segments))
    acc_dpre_i = acc_dpre_t = None
    total_loss = 0.0
    pair_losses: list[float] = []
    peak_temp = 0
    for seg in segments:
        res = cabinet_step(params, img, txt, pos[seg],
                           norm_pairs=norm_k)
        if acc_dpre_i is None:
            acc_dpre_i = np.zeros_like(res.dpre_i)
            acc_dpre_t = np.zeros_like(res.dpre_t)
            logits = res.logits
            n_img, n_txt = res.n_img, res.n_txt
        acc_dpre_i += res.dpre_i
        acc_dpre_t += res.dpre_t
        # 各微段损失按配对数加权后还原为整柜均值
        total_loss += res.loss * res.n_pairs
        pair_losses.extend(res.pair_losses)
        peak_temp = max(peak_temp, res.peak_temp_bytes)

    grads = linear_backward(params, img, txt, acc_dpre_i, acc_dpre_t)
    return StepResult(
        loss=total_loss / k,
        grads=grads,
        n_img=n_img,
        n_txt=n_txt,
        n_pairs=k,
        pair_losses=pair_losses,
        logits=logits,
        dpre_i=acc_dpre_i,
        dpre_t=acc_dpre_t,
        peak_temp_bytes=peak_temp,
    )


def apply_step(params: Params, grads: dict[str, np.ndarray], lr: float | None = None) -> Params:
    """更新口径：普通 SGD。lr 缺省取合同默认值。"""
    if lr is None:
        return sgd_update(params, grads)
    return sgd_update(params, grads, lr)


def numeric_grad_check(params: Params, img: np.ndarray, txt: np.ndarray,
                       pos: np.ndarray, eps: float = 1e-6,
                       probes: int = 6) -> dict[str, float]:
    """有限差分独立校核解析梯度（抽样探测若干参数元素）。

    返回每个探测点的 ``|解析 - 差分|`` 最大值，供测试断言远小于 1e-8
    量级之外的数值误差（差分本身截断误差约 O(eps^2)）。
    """
    base = cabinet_step(params, img, txt, pos)
    rng = np.random.default_rng(0)
    worst = 0.0
    checked = 0
    for name in ("Wi", "bi", "Wt", "bt"):
        arr = getattr(params, name)
        for _ in range(probes):
            idx = tuple(rng.integers(0, s) for s in arr.shape)
            orig = float(arr[idx])
            arr[idx] = orig + eps
            lp = scalar_loss(Params(params.Wi, params.bi, params.Wt,
                                    params.bt, params.tau), img, txt, pos)
            arr[idx] = orig - eps
            lm = scalar_loss(Params(params.Wi, params.bi, params.Wt,
                                    params.bt, params.tau), img, txt, pos)
            arr[idx] = orig
            numeric = (lp - lm) / (2 * eps)
            analytic = float(base.grads[name][idx])
            worst = max(worst, abs(numeric - analytic))
            checked += 1
    return {"max_abs_err": worst, "probes": checked, "eps": eps}

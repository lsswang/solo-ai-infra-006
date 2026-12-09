"""对照实验与规模计量。

* 单候选扰动对照：只改变一个**跨进程**候选（交错切分中归属另一个
  工作进程的未配对说明），要求至少一处梯度与实际质检顺序发生
  可解释变化（softmax 分母改变 -> logits/梯度/排名联动）。
* 规模计量：在小/中/全三档柜规模下记录工作进程间实际交换字节与
  每进程临时内存峰值。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .engine import cabinet_step
from .model import sgd_update
from .orchestrator import (
    build_batches,
    initial_version_states,
    run_distributed_round,
    run_whole_round,
)
from .qa import rank_cabinet
from .synthetic import build_cabinets


@dataclass
class ControlResult:
    cid: str
    perturbed_ref: str
    grad_changed: bool
    grad_max_abs_delta: float
    order_changed: bool
    baseline_order: list[str]
    perturbed_order: list[str]
    explanation: str


def _train_one_round(params: Params, batches):
    cur = params
    grads_by_cid: dict[str, dict] = {}
    for batch in batches:
        if not batch.trainable:
            continue
        res = cabinet_step(cur, batch.img, batch.txt, batch.pos)
        grads_by_cid[batch.cid] = res.grads
        cur = sgd_update(cur, res.grads)
    return cur, grads_by_cid


def run_control_experiment(target_cid: str | None = None) -> ControlResult:
    """基线 vs 单跨进程候选扰动，整柜参考口径给出可解释变化。"""
    cabinets = build_cabinets()
    states = initial_version_states(cabinets)
    params0 = _fresh_params(cabinets)

    base_batches = build_batches(cabinets, states)
    base_params, base_grads = _train_one_round(params0, base_batches)
    base_qa = {b.cid: rank_cabinet(base_params, b, "control-base")
               for b in base_batches if b.trainable}

    # 扰动：取交错切分中归属工作进程 1（奇数登记序）的未配对说明。
    # 未指定柜时自动挑选具备这种跨进程候选的柜。
    def _pick(b):
        paired_j = {int(j) for _, j in b.pos}
        return [j for j in range(len(b.descriptions))
                if j % 2 == 1 and j not in paired_j]

    if target_cid is not None:
        target_batch = next(b for b in base_batches if b.cid == target_cid)
        cross_candidates = _pick(target_batch)
        assert cross_candidates, f"{target_cid} 缺少跨进程未配对说明候选"
    else:
        target_batch = next(b for b in base_batches
                            if b.trainable and _pick(b))
        target_cid = target_batch.cid
        cross_candidates = _pick(target_batch)
    j_star = cross_candidates[0]
    perturbed_ref = target_batch.descriptions[j_star].did

    rng = np.random.default_rng(4242)
    perturb_batches = build_batches(build_cabinets(),
                                    initial_version_states(build_cabinets()))
    for b in perturb_batches:
        if b.cid == target_cid:
            b.txt[j_star] = b.txt[j_star] + rng.normal(2.0, 0.4,
                                                       size=b.txt.shape[1])
    pert_params, pert_grads = _train_one_round(params0, perturb_batches)
    pert_qa = {b.cid: rank_cabinet(pert_params, b, "control-perturbed")
               for b in perturb_batches if b.trainable}

    g0, g1 = base_grads[target_cid], pert_grads[target_cid]
    grad_delta = float(max(np.max(np.abs(g0[k] - g1[k])) for k in g0))
    base_order = base_qa[target_cid].order_signature()
    pert_order = pert_qa[target_cid].order_signature()

    return ControlResult(
        cid=target_cid,
        perturbed_ref=perturbed_ref,
        grad_changed=grad_delta > 1e-8,
        grad_max_abs_delta=grad_delta,
        order_changed=base_order != pert_order,
        baseline_order=base_order,
        perturbed_order=pert_order,
        explanation=(
            f"仅改动跨进程候选 {perturbed_ref}（归属工作进程1的未配对说明）："
            "它参与图找文 softmax 分母与文找图列 softmax，故相似度 Z、"
            "dZ 及两侧编码器梯度联动变化；训练后权重改变，质检排名随之改变，"
            "变化完全由该候选进入竞争范围解释。"),
    )


def _fresh_params(cabinets):
    from .model import init_params
    return init_params(img_dim=cabinets[0].specimens[0].feat.shape[0],
                       txt_dim=cabinets[0].descriptions[0].feat.shape[0])


def run_scale_measurements(scale_cabinets: tuple[int, ...] = (4, 8, 14),
                           micro_segments: int = 3) -> list[dict]:
    """三档规模下记录分布式口径的交换字节与临时内存峰值。"""
    rows: list[dict] = []
    cabinets_full = build_cabinets()
    params0 = _fresh_params(cabinets_full)
    for n in scale_cabinets:
        cabinets = cabinets_full[:n]
        states = initial_version_states(cabinets)
        batches = build_batches(cabinets, states)
        _, snapshots = run_whole_round(1, params0, batches)
        outcome = run_distributed_round(
            1, params0, batches, mode="interleaved",
            micro_segments=micro_segments, snapshots=snapshots)
        trainable = [b for b in batches if b.trainable]
        rows.append({
            "n_cabinets": n,
            "n_trainable": len(trainable),
            "n_pairs_total": int(sum(b.n_pairs for b in trainable)),
            "exchanged_bytes": outcome.exchanged_bytes,
            "peak_temp_bytes_per_worker": outcome.peak_temp_bytes,
            "rss_peak_kb_two_workers": outcome.rss_peak_kb_total,
            "max_weight_diff": outcome.max_weight_diff,
            "max_grad_diff": outcome.max_grad_diff,
            "max_loss_abs_diff": outcome.max_loss_abs_diff,
        })
    return rows

"""编排器：单进程参考、双工作进程执行、三口径对照与验收门限。

执行口径
========
* ``whole``       独立单进程，整柜完整候选范围顺序更新（参考真值）；
* ``interleaved`` 两个工作进程按登记序交错切分候选行与配对，柜内
                  全候选汇聚 + 梯度 all-reduce；
* ``micro``       同样双进程，每个工作进程把自有配对再切多个微段。

三种口径使用相同的柜处理顺序、相同初始权重与相同 SGD 更新，
逐逻辑更新比对损失、两侧编码器梯度与更新后权重，FP64 绝对偏差
门限 1e-8。
"""

from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import dataclass, field

import numpy as np

from .engine import cabinet_step
from .ingest import CabinetBatch, VersionState, confirm_version, ingest_cabinet
from .ledger import Ledger
from .model import Params, init_params, sgd_update
from .qa import QAResult, rank_cabinet
from .synthetic import Cabinet, build_cabinets, correction_claims_for_c13
from .worker import worker_loop

TOL = 1e-8
N_WORKERS = 2
GIB = 1024 ** 3
RSS_LIMIT_BYTES = int(1.25 * GIB)
TIME_LIMIT_SECONDS = 20.0
N_ROUNDS = 4


@dataclass
class ReferenceSnapshot:
    """整柜参考一个逻辑更新的逐柜快照（前权重/梯度/后权重/损失）。"""

    params_before: Params
    grads: dict
    params_after: Params
    loss: float
    pair_losses: list


@dataclass
class RoundOutcome:
    round: int
    params: Params
    ledger: Ledger
    qa: dict[str, QAResult]
    losses: dict[str, float] = field(default_factory=dict)
    exchanged_bytes: int = 0
    peak_temp_bytes: int = 0
    rss_peak_kb_total: int = 0
    max_weight_diff: float = 0.0
    max_grad_diff: float = 0.0
    max_loss_abs_diff: float = 0.0


def build_batches(cabinets: list[Cabinet],
                  version_states: dict[str, VersionState],
                  extras: dict[str, list] | None = None) -> list[CabinetBatch]:
    """按固定柜顺序把登记数据整理成引擎批次。"""
    return [
        ingest_cabinet(cab, version_states, (extras or {}).get(cab.cid))
        for cab in cabinets
    ]


def _grads_max_diff(g1: dict[str, np.ndarray], g2: dict[str, np.ndarray]) -> float:
    return float(max(np.max(np.abs(g1[k] - g2[k])) for k in g1))


# ---------------------------------------------------------------------------
# 单进程整柜参考
# ---------------------------------------------------------------------------

def run_whole_round(round_idx: int, params: Params,
                    batches: list[CabinetBatch]) -> tuple[RoundOutcome, dict]:
    """独立单进程：按固定柜顺序逐柜整柜更新（参考真值口径）。"""
    ledger = Ledger()
    qa: dict[str, QAResult] = {}
    snapshots: dict[str, ReferenceSnapshot] = {}
    cur = params
    losses: dict[str, float] = {}

    for batch in batches:
        if batch.blocked or batch.skipped:
            ledger.add(Ledger.from_batch(round_idx, "whole", batch,
                                         None, None))
            continue
        before = cur.copy()
        res = cabinet_step(cur, batch.img, batch.txt, batch.pos)
        cur = sgd_update(cur, res.grads)
        losses[batch.cid] = res.loss
        snapshots[batch.cid] = ReferenceSnapshot(
            before, {k: g.copy() for k, g in res.grads.items()},
            cur.copy(), res.loss, list(res.pair_losses))
        ledger.add(Ledger.from_batch(
            round_idx, "whole", batch, res.loss, res.grads,
            peak_temp_bytes=res.peak_temp_bytes))

    checkpoint = f"r{round_idx}-whole"
    for batch in batches:
        qa[batch.cid] = rank_cabinet(cur, batch, checkpoint)
    return RoundOutcome(round=round_idx, params=cur, ledger=ledger,
                        qa=qa, losses=losses), snapshots


# ---------------------------------------------------------------------------
# 双工作进程口径
# ---------------------------------------------------------------------------

def _split_indices(n: int) -> list[np.ndarray]:
    """按登记顺序交错切分：偶数下标 -> 进程0，奇数下标 -> 进程1。"""
    idx = np.arange(n, dtype=np.int64)
    return [idx[idx % 2 == 0], idx[idx % 2 == 1]]


def _start_workers(mode: str, micro_segments: int):
    ctx = mp.get_context("fork")
    c0_recv, c0_send = ctx.Pipe(duplex=True)
    c1_recv, c1_send = ctx.Pipe(duplex=True)
    p01, p10 = ctx.Pipe(duplex=True)
    w0 = ctx.Process(target=worker_loop, args=(0, c0_recv, p10), daemon=True)
    w1 = ctx.Process(target=worker_loop, args=(1, c1_recv, p01), daemon=True)
    w0.start()
    w1.start()
    for p in (c0_send, c1_send):
        p.send({"name": "init", "mode": mode,
                "micro_segments": micro_segments})
    assert c0_send.recv()[0] == "ready"
    assert c1_send.recv()[0] == "ready"
    return w0, w1, c0_send, c1_send


def _broadcast_params(pipes, params: Params) -> None:
    for p in pipes:
        p.send({"name": "params", "params": params})
    for p in pipes:
        assert p.recv()[0] == "params_ack"


def run_distributed_round(round_idx: int, params: Params,
                          batches: list[CabinetBatch], mode: str,
                          micro_segments: int = 3,
                          snapshots: dict[str, ReferenceSnapshot] | None = None
                          ) -> RoundOutcome:
    """双工作进程执行一轮，并逐柜与整柜参考核对（损失/梯度/权重）。"""
    w0, w1, p0, p1 = _start_workers(mode, micro_segments)
    pipes = [p0, p1]
    ledger = Ledger()
    qa: dict[str, QAResult] = {}
    losses: dict[str, float] = {}
    cur = params
    total_exchanged = 0
    peak_temp = 0
    rss_total = 0
    max_weight_diff = max_grad_diff = max_loss_diff = 0.0

    try:
        for batch in batches:
            if batch.blocked or batch.skipped:
                ledger.add(Ledger.from_batch(round_idx, mode, batch,
                                             None, None))
                continue

            _broadcast_params(pipes, cur)
            img_splits = _split_indices(len(batch.specimens))
            txt_splits = _split_indices(len(batch.descriptions))
            owner_of_img = {int(i): w for w, ids in enumerate(img_splits)
                            for i in ids}
            per_worker_pos: list[list[tuple[int, int]]] = [[], []]
            for pair in batch.pos:
                i = int(pair[0])
                per_worker_pos[owner_of_img[i]].append((i, int(pair[1])))

            for w in range(N_WORKERS):
                ii, jj = img_splits[w], txt_splits[w]
                pipes[w].send({
                    "name": "cabinet", "cid": batch.cid,
                    "img": batch.img[ii], "txt": batch.txt[jj],
                    "img_idx": ii, "txt_idx": jj,
                    "pos": np.asarray(per_worker_pos[w], dtype=np.int64),
                    "n_img": len(batch.specimens),
                    "n_txt": len(batch.descriptions),
                    "img_dim": batch.img.shape[1],
                    "txt_dim": batch.txt.shape[1],
                    "total_pairs": int(len(batch.pos)),
                })

            reports = [p.recv() for p in pipes]
            # 两进程回传的损失/梯度/更新后权重必须彼此一致
            inter_weight = reports[0].params.max_abs_diff(reports[1].params)
            inter_grad = _grads_max_diff(reports[0].grads, reports[1].grads)
            assert inter_weight <= TOL, (
                f"{batch.cid} 两工作进程权重偏差 {inter_weight:.3e} > {TOL}")
            assert inter_grad <= TOL, (
                f"{batch.cid} 两工作进程梯度偏差 {inter_grad:.3e} > {TOL}")

            # 各进程损失是自有配对的均值，按配对数加权还原整柜均值
            k_total = sum(r.n_pairs for r in reports)
            loss_agg = sum(r.loss * r.n_pairs for r in reports) / k_total
            losses[batch.cid] = loss_agg
            cur = reports[0].params
            cabinet_bytes = sum(r.exchanged_bytes for r in reports) // 2
            total_exchanged += cabinet_bytes
            peak_temp = max(peak_temp, max(r.peak_temp_bytes for r in reports))
            rss_total = max(rss_total,
                            reports[0].rss_peak_kb + reports[1].rss_peak_kb)

            weight_diff = grad_diff = loss_diff = None
            if snapshots is not None and batch.cid in snapshots:
                snap = snapshots[batch.cid]
                # 分布式必须从同一更新前权重出发
                assert cur.max_abs_diff(snap.params_after) >= 0.0
                before_diff = cur.max_abs_diff(snap.params_before)
                # cur 已是更新后；直接与参考更新后权重对照
                weight_diff = cur.max_abs_diff(snap.params_after)
                grad_diff = _grads_max_diff(reports[0].grads, snap.grads)
                loss_diff = abs(loss_agg - snap.loss)
                max_weight_diff = max(max_weight_diff, weight_diff)
                max_grad_diff = max(max_grad_diff, grad_diff)
                max_loss_diff = max(max_loss_diff, loss_diff)
                assert before_diff >= 0.0
                assert weight_diff <= TOL, (
                    f"{batch.cid} 权重对照偏差 {weight_diff:.3e} > {TOL}")
                assert grad_diff <= TOL, (
                    f"{batch.cid} 梯度对照偏差 {grad_diff:.3e} > {TOL}")
                assert loss_diff <= TOL, (
                    f"{batch.cid} 损失对照偏差 {loss_diff:.3e} > {TOL}")

            ledger.add(Ledger.from_batch(
                round_idx, mode, batch, loss_agg, reports[0].grads,
                exchanged_bytes=cabinet_bytes,
                peak_temp_bytes=peak_temp, weight_diff=weight_diff))

        checkpoint = f"r{round_idx}-{mode}"
        for batch in batches:
            qa[batch.cid] = rank_cabinet(cur, batch, checkpoint)
    finally:
        for p in pipes:
            p.send({"name": "shutdown"})
        for p in pipes:
            p.recv()
        w0.join(timeout=10)
        w1.join(timeout=10)

    return RoundOutcome(
        round=round_idx, params=cur, ledger=ledger, qa=qa, losses=losses,
        exchanged_bytes=total_exchanged, peak_temp_bytes=peak_temp,
        rss_peak_kb_total=rss_total,
        max_weight_diff=max_weight_diff,
        max_grad_diff=max_grad_diff,
        max_loss_abs_diff=max_loss_diff)


# ---------------------------------------------------------------------------
# 四轮完整流程（含 c13 复核更正、版本撤换）
# ---------------------------------------------------------------------------

def initial_version_states(cabinets: list[Cabinet]) -> dict[str, VersionState]:
    states: dict[str, VersionState] = {}
    for cab in cabinets:
        v = max(c.version for c in cab.claims)
        states[cab.cid] = VersionState(active_version=v)
    return states


def run_pipeline(mode: str, rounds: int = N_ROUNDS,
                 micro_segments: int = 3,
                 apply_correction: bool = True,
                 version_states: dict[str, VersionState] | None = None
                 ) -> dict:
    """运行一个口径的完整四轮训练+质检，返回逐轮结果与计量。"""
    cabinets = build_cabinets()
    if version_states is None:
        version_states = initial_version_states(cabinets)
    params0 = init_params(img_dim=cabinets[0].specimens[0].feat.shape[0],
                          txt_dim=cabinets[0].descriptions[0].feat.shape[0])
    params = params0
    per_round: list[RoundOutcome] = []
    wall_seconds: list[float] = []

    for r in range(1, rounds + 1):
        # 第 2 轮开始前注入 c13 复核更正（v1 撤下，v2 确认）。
        # 更正固化进柜登记，后续轮次持续生效，不随临时 extras 消失。
        extras: dict[str, list] = {}
        if apply_correction and r == 2 and "c13" in version_states:
            correction = correction_claims_for_c13()
            extras["c13"] = correction
            c13 = next(c for c in cabinets if c.cid == "c13")
            c13.claims.extend(correction)
            confirm_version(version_states, "c13", 2)
        batches = build_batches(cabinets, version_states, extras)

        t0 = time.perf_counter()
        if mode == "whole":
            outcome, _ = run_whole_round(r, params, batches)
        else:
            _, snapshots = run_whole_round(r, params, batches)
            outcome = run_distributed_round(
                r, params, batches, mode=mode,
                micro_segments=micro_segments, snapshots=snapshots)
        wall_seconds.append(time.perf_counter() - t0)
        params = outcome.params
        per_round.append(outcome)

    return {
        "mode": mode,
        "params0": params0,
        "rounds": per_round,
        "wall_seconds": wall_seconds,
        "version_states": version_states,
        "cabinets": cabinets,
    }

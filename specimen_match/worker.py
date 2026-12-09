"""工作进程：跨进程候选汇聚与梯度 all-reduce，含交换字节/临时内存计量。

拓扑
====
* 父进程（编排器）经命令管线下发参数与柜任务；
* 两个工作进程之间另有一条直连数据管线，**工作进程间**的候选汇聚与
  梯度归并走这条管线，字节数按 pickle 实际线格式逐方向计量；
* 父->子的参数广播不计入“工作进程间交换字节”，报告中分别列示。

每个柜的分布式协议（交错切分与多微段同构）
==========================================
1. 候选汇聚：双方各自发送归属的标本/说明特征行及全局下标，
   重建**同柜完整有效候选范围**（合同：跨进程也不得缩小候选集）；
2. 双方在完整数组上做同一前向，得到位级一致的 logits/softmax；
3. 参数梯度只累积本进程归属候选行（交错）或本进程微段（多微段），
   无配对的进程贡献零梯度但照常参与归并；
4. 四组参数梯度 all-reduce 求和 -> 双方梯度一致；
5. 双方各自执行同一 SGD 更新 -> 权重一致，回传父进程复核。
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass

import numpy as np

from .engine import cabinet_step, linear_backward, micro_steps
from .model import Params, sgd_update


@dataclass
class WorkerReport:
    cid: str
    loss: float
    grads: dict
    params: Params
    n_pairs: int
    exchanged_bytes: int          # 本柜工作进程间交换字节（双向合计）
    cumulative_bytes: int
    peak_temp_bytes: int
    rss_peak_kb: int


def _send_measured(pipe, obj, counter: list[int]) -> None:
    wire = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    counter.append(len(wire))
    pipe.send_bytes(wire)


def _recv_measured(pipe) -> object:
    raw = pipe.recv_bytes()
    return pickle.loads(raw)


def _gather_candidates(peer, rank, img, txt, img_idx, txt_idx,
                       n_img, n_txt, img_dim, txt_dim, byte_counter):
    """双向交换归属候选行，双方重建同序完整候选矩阵。"""
    payload = {
        "img_idx": np.asarray(img_idx, dtype=np.int64),
        "img_rows": np.asarray(img, dtype=np.float64),
        "txt_idx": np.asarray(txt_idx, dtype=np.int64),
        "txt_rows": np.asarray(txt, dtype=np.float64),
    }
    _send_measured(peer, payload, byte_counter)
    other = _recv_measured(peer)

    full_img = np.zeros((n_img, img_dim), dtype=np.float64)
    full_txt = np.zeros((n_txt, txt_dim), dtype=np.float64)
    for idx, rows, target in (
        (payload["img_idx"], payload["img_rows"], full_img),
        (payload["txt_idx"], payload["txt_rows"], full_txt),
    ):
        for local, global_idx in enumerate(idx):
            target[global_idx] = rows[local]
    for idx, rows, target in (
        (other["img_idx"], other["img_rows"], full_img),
        (other["txt_idx"], other["txt_rows"], full_txt),
    ):
        for local, global_idx in enumerate(idx):
            target[global_idx] = rows[local]
    return full_img, full_txt


def _all_reduce_dpre(peer, dpre_i, dpre_t, byte_counter):
    """两进程 dPre all-reduce：互发完整候选行梯度后逐元素求和。

    归并点选在 dPre 而不是参数梯度：dZ 稠密，每个候选行的 dPre 都
    可能含跨进程贡献，先求和再做线性层反向才与整柜参考等价。
    """
    payload = {"dpre_i": dpre_i, "dpre_t": dpre_t}
    _send_measured(peer, payload, byte_counter)
    other = _recv_measured(peer)
    return (dpre_i + other["dpre_i"], dpre_t + other["dpre_t"])


def worker_loop(rank: int, cmd_pipe, peer_pipe) -> None:
    """工作进程主循环（由 multiprocessing.Process 启动）。"""
    import resource

    params: Params | None = None
    mode: str = "interleaved"
    micro_segments: int = 1
    cumulative_bytes = 0
    peak_temp = 0

    while True:
        cmd = cmd_pipe.recv()
        name = cmd["name"]

        if name == "init":
            mode = cmd["mode"]
            micro_segments = int(cmd.get("micro_segments", 1))
            cmd_pipe.send(("ready", rank))
            continue

        if name == "params":
            params = cmd["params"]
            cmd_pipe.send(("params_ack", rank))
            continue

        if name == "cabinet":
            byte_counter: list[int] = []
            local_img = np.asarray(cmd["img"], dtype=np.float64)
            local_txt = np.asarray(cmd["txt"], dtype=np.float64)
            img_idx = np.asarray(cmd["img_idx"], dtype=np.int64)
            txt_idx = np.asarray(cmd["txt_idx"], dtype=np.int64)
            owned_pos = np.asarray(cmd["pos"], dtype=np.int64).reshape(-1, 2)
            n_img, n_txt = cmd["n_img"], cmd["n_txt"]
            img_dim, txt_dim = cmd["img_dim"], cmd["txt_dim"]

            full_img, full_txt = _gather_candidates(
                peer_pipe, rank, local_img, local_txt, img_idx, txt_idx,
                n_img, n_txt, img_dim, txt_dim, byte_counter)

            if mode == "micro":
                result = micro_steps(params, full_img, full_txt, owned_pos,
                                     np.ones(n_img, dtype=bool),
                                     np.ones(n_txt, dtype=bool),
                                     micro_segments,
                                     total_pairs=cmd["total_pairs"])
            else:
                result = cabinet_step(params, full_img, full_txt, owned_pos,
                                      norm_pairs=cmd["total_pairs"])
            shard_temp = result.peak_temp_bytes + full_img.nbytes + full_txt.nbytes
            peak_temp = max(peak_temp, shard_temp)

            # dPre all-reduce（双方对完整候选行的贡献求和），再各自反向
            red_i, red_t = _all_reduce_dpre(
                peer_pipe, result.dpre_i, result.dpre_t, byte_counter)
            reduced = linear_backward(params, full_img, full_txt, red_i, red_t)
            new_params = sgd_update(params, reduced)
            params = new_params

            exchanged = sum(byte_counter)
            cumulative_bytes += exchanged
            rss_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            cmd_pipe.send(WorkerReport(
                cid=cmd["cid"], loss=result.loss, grads=reduced,
                params=new_params, n_pairs=result.n_pairs,
                exchanged_bytes=exchanged,
                cumulative_bytes=cumulative_bytes,
                peak_temp_bytes=peak_temp,
                rss_peak_kb=rss_kb,
            ))
            continue

        if name == "shutdown":
            cmd_pipe.send(("bye", rank, cumulative_bytes, peak_temp))
            cmd_pipe.close()
            peer_pipe.close()
            return

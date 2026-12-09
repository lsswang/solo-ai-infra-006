"""质检排名：用刚确认的模型版本在同柜给出双向排名。

口径
====
* 打分与训练同源：``Z = H_img @ H_txt.T / tau``（同柜完整有效候选）。
* 排名规则：得分从高到低；同分按**登记顺序**（稳定排序，numpy stable
  sort 对相等键保持原下标顺序）。
* 只用已确认且未撤下的配对版本产生的模型权重；撤下版本不得混用，
  由 ``checkpoint_version`` 显式绑定并在输出中记录。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ingest import CabinetBatch
from .model import Params, encode


@dataclass
class RankedItem:
    ref: str
    order: int
    score: float


@dataclass
class QAResult:
    cid: str
    checkpoint_version: str          # 绑定的模型版本（轮次+权重指纹）
    pair_version: int | None         # 绑定的配对版本
    img_to_txt: dict[str, list[RankedItem]]
    txt_to_img: dict[str, list[RankedItem]]
    blocked: bool = False
    reason: str = ""

    def order_signature(self) -> list[str]:
        """扁平化排名顺序签名，供对照实验比较“实际质检顺序”。"""
        sig: list[str] = []
        for sid, items in self.img_to_txt.items():
            sig.extend([f"{sid}>{x.ref}" for x in items])
        return sig


def _stable_desc(scores: np.ndarray, refs: list[str],
                 orders: list[int]) -> list[RankedItem]:
    # np.argsort(kind="stable") 对相等分数保持登记顺序；取负号实现降序
    order = np.argsort(-scores, kind="stable")
    return [RankedItem(ref=refs[i], order=orders[i],
                       score=float(scores[i])) for i in order]


def rank_cabinet(params: Params, batch: CabinetBatch,
                 checkpoint_version: str) -> QAResult:
    if batch.blocked:
        return QAResult(cid=batch.cid,
                        checkpoint_version=checkpoint_version,
                        pair_version=batch.version,
                        img_to_txt={}, txt_to_img={},
                        blocked=True, reason=batch.block_reason)

    hi, _ = encode(batch.img, params.Wi, params.bi)
    ht, _ = encode(batch.txt, params.Wt, params.bt)
    z = (hi @ ht.T) / params.tau

    s_refs = [s.sid for s in batch.specimens]
    s_orders = [s.order for s in batch.specimens]
    d_refs = [d.did for d in batch.descriptions]
    d_orders = [d.order for d in batch.descriptions]

    img_to_txt: dict[str, list[RankedItem]] = {}
    for i, sid in enumerate(s_refs):
        img_to_txt[sid] = _stable_desc(z[i, :], d_refs, d_orders)

    txt_to_img: dict[str, list[RankedItem]] = {}
    for j, did in enumerate(d_refs):
        txt_to_img[did] = _stable_desc(z[:, j], s_refs, s_orders)

    return QAResult(cid=batch.cid,
                    checkpoint_version=checkpoint_version,
                    pair_version=batch.version,
                    img_to_txt=img_to_txt,
                    txt_to_img=txt_to_img)

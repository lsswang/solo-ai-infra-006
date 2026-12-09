"""逐次训练账：每个逻辑更新都可查到实际参与竞争的全部要素。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np

from .ingest import CabinetBatch


@dataclass
class LedgerEntry:
    round: int
    mode: str                       # whole | interleaved | micro
    cid: str
    version: int | None
    status: str                     # updated | skipped | blocked
    loss: float | None
    n_pairs: int
    n_specimens: int                # 有效标本数（竞争范围）
    n_descriptions: int             # 有效说明数（竞争范围）
    competing_specimens: list[str]
    competing_descriptions: list[str]
    pair_ids: list[str]
    excluded: list[dict]
    reason: str = ""
    exchanged_bytes: int = 0
    peak_temp_bytes: int = 0
    grad_norm_img: float | None = None
    grad_norm_txt: float | None = None
    weight_max_abs_diff_vs_whole: float | None = None

    def to_jsonable(self) -> dict:
        d = asdict(self)
        return d


class Ledger:
    """内存台账，可导出 JSONL 并按柜/轮次/状态/模式检索复核。"""

    def __init__(self) -> None:
        self._entries: list[LedgerEntry] = []

    def add(self, entry: LedgerEntry) -> None:
        self._entries.append(entry)

    def all(self) -> list[LedgerEntry]:
        return list(self._entries)

    def query(self, *, cid: str | None = None, round: int | None = None,
              mode: str | None = None, status: str | None = None) -> list[LedgerEntry]:
        out = []
        for e in self._entries:
            if cid is not None and e.cid != cid:
                continue
            if round is not None and e.round != round:
                continue
            if mode is not None and e.mode != mode:
                continue
            if status is not None and e.status != status:
                continue
            out.append(e)
        return out

    def export_jsonl(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for e in self._entries:
                f.write(json.dumps(e.to_jsonable(), ensure_ascii=False) + "\n")

    @staticmethod
    def from_batch(round: int, mode: str, batch: CabinetBatch,
                   loss: float | None, grads: dict[str, np.ndarray] | None,
                   exchanged_bytes: int = 0, peak_temp_bytes: int = 0,
                   weight_diff: float | None = None) -> LedgerEntry:
        if batch.blocked:
            status, reason = "blocked", batch.block_reason
        elif batch.skipped:
            status, reason = "skipped", batch.skip_reason
        else:
            status, reason = "updated", ""
        pair_ids = [f"{batch.specimens[i].sid}->{batch.descriptions[j].did}"
                    for i, j in batch.pos]
        gn_i = gn_t = None
        if grads is not None:
            gn_i = float(np.hypot(np.linalg.norm(grads["Wi"]),
                                  np.linalg.norm(grads["bi"])))
            gn_t = float(np.hypot(np.linalg.norm(grads["Wt"]),
                                  np.linalg.norm(grads["bt"])))
        return LedgerEntry(
            round=round, mode=mode, cid=batch.cid, version=batch.version,
            status=status, loss=loss, n_pairs=len(batch.pos),
            n_specimens=len(batch.specimens),
            n_descriptions=len(batch.descriptions),
            competing_specimens=[s.sid for s in batch.specimens],
            competing_descriptions=[d.did for d in batch.descriptions],
            pair_ids=pair_ids,
            excluded=[asdict(x) for x in batch.exclusions],
            reason=reason,
            exchanged_bytes=exchanged_bytes,
            peak_temp_bytes=peak_temp_bytes,
            grad_norm_img=gn_i,
            grad_norm_txt=gn_t,
            weight_max_abs_diff_vs_whole=weight_diff,
        )

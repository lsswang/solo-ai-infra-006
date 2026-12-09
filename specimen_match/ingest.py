"""登记口径：去重、矛盾配对判定、有效候选筛选与版本管理。

规则（与合同逐条对应）
======================
* 同一 ``(标本, 说明, 版本)`` 重复上报只计一项贡献，其余记为重复并
  写明未纳入原因。
* 同一版本内出现矛盾配对（一个标本指向多个说明，或一个说明被多个
  标本指向）=> 该版本在该柜整体阻止更新，保留其他合法柜；复核后
  用更高版本重新确认，可在下一次正常训练中更正。
* 失效标本/失效说明不进入有效候选范围，台账写明未纳入原因。
* 只有 0 或 1 个有效配对的柜不产生训练信号（原因入台账）。
* 质检只能读取当前**已确认且未撤下**的配对版本。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .synthetic import Cabinet, Description, PairClaim, Specimen


@dataclass
class Exclusion:
    kind: str          # duplicate | invalid_specimen | invalid_description | ...
    ref: str
    reason: str


@dataclass
class CabinetBatch:
    """一个柜在某一版本下可直接喂给引擎的完整有效候选范围。"""

    cid: str
    version: int | None
    img: np.ndarray
    txt: np.ndarray
    pos: np.ndarray                     # (k, 2) 配对在完整数组中的下标
    specimens: list[Specimen]
    descriptions: list[Description]
    exclusions: list[Exclusion] = field(default_factory=list)
    blocked: bool = False
    block_reason: str = ""
    skipped: bool = False
    skip_reason: str = ""

    @property
    def trainable(self) -> bool:
        return not (self.blocked or self.skipped)

    @property
    def n_pairs(self) -> int:
        return int(len(self.pos))

    @property
    def n_img(self) -> int:
        return int(len(self.specimens))

    @property
    def n_txt(self) -> int:
        return int(len(self.descriptions))


@dataclass
class VersionState:
    """柜级配对版本状态。新版本确认后旧配对版本即撤下。"""

    active_version: int | None = None
    withdrawn_versions: list[int] = field(default_factory=list)


def _dedupe_claims(claims: list[PairClaim]) -> tuple[list[PairClaim], list[Exclusion]]:
    seen: set[tuple[str, str, int]] = set()
    unique: list[PairClaim] = []
    exclusions: list[Exclusion] = []
    for c in claims:
        key = (c.sid, c.did, c.version)
        if key in seen:
            exclusions.append(Exclusion(
                "duplicate", f"{c.sid}|{c.did}|v{c.version}",
                f"重复上报同版本配对，提交者 {c.submitter}，只计一项贡献"))
            continue
        seen.add(key)
        unique.append(c)
    return unique, exclusions


def _contradiction(claims: list[PairClaim]) -> str:
    """返回矛盾描述；无矛盾返回空串。按版本分别检查。"""
    by_version: dict[int, list[PairClaim]] = {}
    for c in claims:
        by_version.setdefault(c.version, []).append(c)
    for version, group in sorted(by_version.items()):
        s2d: dict[str, set[str]] = {}
        d2s: dict[str, set[str]] = {}
        for c in group:
            s2d.setdefault(c.sid, set()).add(c.did)
            d2s.setdefault(c.did, set()).add(c.sid)
        bad_s = {s: ds for s, ds in s2d.items() if len(ds) > 1}
        bad_d = {d: ss for d, ss in d2s.items() if len(ss) > 1}
        if bad_s or bad_d:
            parts = []
            for s, ds in bad_s.items():
                parts.append(f"标本 {s} 同时配给 {sorted(ds)}")
            for d, ss in bad_d.items():
                parts.append(f"说明 {d} 同时来自 {sorted(ss)}")
            return f"版本 v{version} 存在矛盾配对：" + "；".join(parts)
    return ""


def ingest_cabinet(cabinet: Cabinet,
                   active_versions: dict[str, VersionState],
                   extra_claims: list[PairClaim] | None = None) -> CabinetBatch:
    """按当前已确认版本把一个柜整理成引擎批次。

    ``extra_claims`` 用于在训练轮次之间注入复核更正（如 c13 的 v2）。
    选择口径：只取该柜当前激活版本的上报；若该版本被判定矛盾，
    整柜阻止，不回退到旧版本（旧版本已随确认而撤下）。
    """
    all_claims = list(cabinet.claims) + list(extra_claims or [])
    unique, exclusions = _dedupe_claims(all_claims)

    state = active_versions.get(cabinet.cid, VersionState())
    version = state.active_version
    if version is None:
        # 首次确认：取出现过的最高版本作为待确认版本
        version = max((c.version for c in unique), default=None)

    version_claims = [c for c in unique if c.version == version]
    contradiction = _contradiction(version_claims)

    valid_specimens = [s for s in cabinet.specimens if s.valid]
    valid_descriptions = [d for d in cabinet.descriptions if d.valid]
    for s in cabinet.specimens:
        if not s.valid:
            exclusions.append(Exclusion(
                "invalid_specimen", s.sid,
                f"失效标本未纳入有效候选：{s.note or '未说明原因'}"))
    for d in cabinet.descriptions:
        if not d.valid:
            exclusions.append(Exclusion(
                "invalid_description", d.did,
                f"失效说明未纳入有效候选：{d.note or '未说明原因'}"))

    img = np.vstack([s.feat for s in valid_specimens]) if valid_specimens \
        else np.zeros((0, 0), dtype=np.float64)
    txt = np.vstack([d.feat for d in valid_descriptions]) if valid_descriptions \
        else np.zeros((0, 0), dtype=np.float64)
    s_index = {s.sid: i for i, s in enumerate(valid_specimens)}
    d_index = {d.did: i for i, d in enumerate(valid_descriptions)}

    blocked = bool(contradiction)
    pos_rows: list[tuple[int, int]] = []
    if not blocked:
        for c in version_claims:
            if c.sid not in s_index:
                exclusions.append(Exclusion(
                    "invalid_specimen", c.sid,
                    f"配对引用的标本无效或缺失（v{c.version}）"))
                continue
            if c.did not in d_index:
                exclusions.append(Exclusion(
                    "invalid_description", c.did,
                    f"配对引用的说明无效或缺失（v{c.version}，尾段缺失场景）"))
                continue
            pos_rows.append((s_index[c.sid], d_index[c.did]))

    batch = CabinetBatch(
        cid=cabinet.cid,
        version=version,
        img=img.astype(np.float64),
        txt=txt.astype(np.float64),
        pos=np.array(pos_rows, dtype=np.int64).reshape(-1, 2),
        specimens=valid_specimens,
        descriptions=valid_descriptions,
        exclusions=exclusions,
        blocked=blocked,
        block_reason=contradiction,
    )

    if not blocked:
        if len(pos_rows) == 0:
            batch.skipped, batch.skip_reason = True, "无有效配对，不产生训练信号"
        elif len(pos_rows) == 1:
            # 合同硬规则：只有一对有效标本的柜不产生训练信号
            batch.skipped, batch.skip_reason = True, \
                "柜内仅 1 对有效配对，按合同不产生训练信号"
    return batch


def confirm_version(active_versions: dict[str, VersionState],
                    cid: str, version: int) -> None:
    """确认新版本：旧激活版本转入已撤下清单（质检不得再混用）。"""
    state = active_versions.setdefault(cid, VersionState())
    if state.active_version is not None and state.active_version != version:
        state.withdrawn_versions.append(state.active_version)
    state.active_version = version

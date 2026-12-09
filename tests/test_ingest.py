"""登记口径测试：去重、矛盾阻柜、单配对无信号、尾段缺说明、版本撤换。"""

from specimen_match.ingest import VersionState, confirm_version, ingest_cabinet
from specimen_match.orchestrator import build_batches
from specimen_match.synthetic import (
    build_cabinets,
    correction_claims_for_c13,
)


def _states(cabinets):
    return {c.cid: VersionState(active_version=1) for c in cabinets}


def test_cabinet_inventory_constraints():
    """至少 12 柜、每柜最多 24 对，且训练柜数量达标。"""
    cabinets = build_cabinets()
    assert len(cabinets) >= 12
    states = _states(cabinets)
    batches = build_batches(cabinets, states)
    for b in batches:
        assert b.n_pairs <= 24
    trainable = [b for b in batches if b.trainable]
    assert len(trainable) >= 12


def test_single_pair_cabinet_produces_no_signal():
    cabinets = build_cabinets()
    batch = ingest_cabinet(next(c for c in cabinets if c.cid == "c11"),
                           _states(cabinets))
    assert batch.skipped and not batch.blocked
    assert "1 对有效配对" in batch.skip_reason
    # 失效项被剔除并写明原因
    refs = {e.ref for e in batch.exclusions}
    assert "c11-bad-s" in refs and "c11-bad-d" in refs


def test_duplicate_claim_counts_once():
    cabinets = build_cabinets()
    batch = ingest_cabinet(next(c for c in cabinets if c.cid == "c13"),
                           _states(cabinets))
    dupes = [e for e in batch.exclusions if e.kind == "duplicate"]
    # 常规登记已有 s01->d01，随后又追加两次同版本上报 -> 两条重复
    assert len(dupes) == 2
    assert all("c13-s01" in e.ref for e in dupes)


def test_contradiction_blocks_cabinet_only():
    cabinets = build_cabinets()
    states = _states(cabinets)
    batches = build_batches(cabinets, states)
    c13 = next(b for b in batches if b.cid == "c13")
    assert c13.blocked and "矛盾配对" in c13.block_reason
    # 其他合法柜不受连坐
    assert all(not b.blocked for b in batches if b.cid != "c13")
    # 阻柜不产生配对下标
    assert c13.n_pairs == 0


def test_correction_version_unblocks_next_round():
    """复核更正：v1 撤下、v2 确认，下一次正常训练恢复更新。"""
    cabinets = build_cabinets()
    states = _states(cabinets)
    blocked = ingest_cabinet(next(c for c in cabinets if c.cid == "c13"),
                             states)
    assert blocked.blocked

    confirm_version(states, "c13", 2)
    corrected = ingest_cabinet(
        next(c for c in cabinets if c.cid == "c13"), states,
        correction_claims_for_c13())
    assert not corrected.blocked and not corrected.skipped
    assert corrected.version == 2
    assert states["c13"].withdrawn_versions == [1]
    assert corrected.n_pairs == 5


def test_missing_tail_description_does_not_stall():
    """尾段缺一个有效说明：有效说明更少，仍能整理出完整批次。"""
    cabinets = build_cabinets()
    batch = ingest_cabinet(next(c for c in cabinets if c.cid == "c12"),
                           _states(cabinets))
    assert batch.trainable
    assert batch.n_txt == len(batch.descriptions)
    # 尾段标本的说明失效：有效标本多于有效说明，流程仍正常产出完整批次
    assert batch.n_img > batch.n_txt
    assert batch.img.shape[0] == batch.n_img
    assert batch.txt.shape[0] == batch.n_txt
    # 失效说明确实被剔除（登记 8 件、有效 7 件）
    assert len(next(c for c in cabinets if c.cid == "c12").descriptions) \
        == batch.n_txt + 1
    reasons = " ".join(e.reason for e in batch.exclusions)
    assert "失效说明" in reasons
    # 引擎直接消费不报错，且 logits 形状与有效候选一致
    from specimen_match.engine import cabinet_step
    from specimen_match.model import init_params
    params = init_params(batch.img.shape[1], batch.txt.shape[1])
    res = cabinet_step(params, batch.img, batch.txt, batch.pos)
    assert res.logits.shape == (batch.n_img, batch.n_txt)


def test_c14_empty_worker_and_positive_only_micro_segment():
    """c14：交错切分下进程1无配对；进程0首段仅正例，分母仍是整柜。"""
    cabinets = build_cabinets()
    batch = ingest_cabinet(next(c for c in cabinets if c.cid == "c14"),
                           _states(cabinets))
    assert batch.trainable
    owner = [i for i, _ in batch.pos]
    # 全部配对落在偶数登记序（工作进程0）
    assert all(i % 2 == 0 for i in owner)
    # 奇数登记序仍有有效候选进入竞争范围
    assert len(batch.specimens) >= 8


def test_withdrawn_pair_version_not_mixed_into_qa():
    """质检只能绑定当前激活配对版本；撤下版本不得混用。"""
    cabinets = build_cabinets()
    states = _states(cabinets)
    v1 = ingest_cabinet(next(c for c in cabinets if c.cid == "c13"), states)
    assert v1.blocked  # v1 本就矛盾，确认不了合法训练
    confirm_version(states, "c13", 2)
    v2 = ingest_cabinet(next(c for c in cabinets if c.cid == "c13"),
                        states, correction_claims_for_c13())
    assert v2.version == 2 and 1 in states["c13"].withdrawn_versions
    assert v2.trainable

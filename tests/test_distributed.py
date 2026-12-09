"""三口径等价测试：整柜 / 交错切分 / 每进程多微段，四轮权重确认。"""

import pytest

from specimen_match.orchestrator import (
    TOL,
    build_batches,
    initial_version_states,
    run_distributed_round,
    run_pipeline,
    run_whole_round,
)
from specimen_match.synthetic import build_cabinets

pytestmark = pytest.mark.skipif(
    __import__("os").environ.get("SKIP_MP") == "1",
    reason="多进程测试被环境变量跳过",
)


def _setup():
    cabinets = build_cabinets()
    states = initial_version_states(cabinets)
    batches = build_batches(cabinets, states)
    first = next(b for b in batches if b.trainable)
    from specimen_match.model import init_params
    params = init_params(first.img.shape[1], first.txt.shape[1])
    return cabinets, states, batches, params


def test_interleaved_matches_whole_one_round():
    _, _, batches, params = _setup()
    whole, snapshots = run_whole_round(1, params, batches)
    dist = run_distributed_round(1, params, batches, "interleaved",
                                 snapshots=snapshots)
    assert whole.params.max_abs_diff(dist.params) <= TOL
    assert dist.max_weight_diff <= TOL
    assert dist.max_grad_diff <= TOL
    assert dist.max_loss_abs_diff <= TOL


def test_micro_matches_whole_one_round():
    _, _, batches, params = _setup()
    whole, snapshots = run_whole_round(1, params, batches)
    dist = run_distributed_round(1, params, batches, "micro",
                                 micro_segments=3, snapshots=snapshots)
    assert whole.params.max_abs_diff(dist.params) <= TOL
    assert dist.max_weight_diff <= TOL
    assert dist.max_grad_diff <= TOL


def test_qa_rankings_identical_across_modes():
    _, _, batches, params = _setup()
    whole, snapshots = run_whole_round(1, params, batches)
    dist = run_distributed_round(1, params, batches, "interleaved",
                                 snapshots=snapshots)
    for cid, qa_w in whole.qa.items():
        qa_d = dist.qa[cid]
        assert qa_w.blocked == qa_d.blocked
        assert qa_w.order_signature() == qa_d.order_signature()
        # 文找图排名同样一致
        for did in qa_w.txt_to_img:
            assert [x.ref for x in qa_w.txt_to_img[did]] == \
                   [x.ref for x in qa_d.txt_to_img[did]]


def test_four_round_weight_confirmation_all_modes():
    """四轮训练后三口径权重两两一致，且每轮偏差都入账且 <= 1e-8。"""
    ref = run_pipeline("whole", rounds=4)
    inter = run_pipeline("interleaved", rounds=4)
    micro = run_pipeline("micro", rounds=4, micro_segments=3)

    assert len(ref["rounds"]) == 4
    for r in range(4):
        p_ref = ref["rounds"][r].params
        p_inter = inter["rounds"][r].params
        p_micro = micro["rounds"][r].params
        assert p_ref.max_abs_diff(p_inter) <= TOL
        assert p_ref.max_abs_diff(p_micro) <= TOL
        for outcome in (inter["rounds"][r], micro["rounds"][r]):
            assert outcome.max_weight_diff <= TOL
            assert outcome.max_grad_diff <= TOL
            assert outcome.max_loss_abs_diff <= TOL


def test_c13_correction_takes_effect_from_round_two():
    """第1轮 c13 阻柜；第2轮更正后恢复训练，且不影响其他柜台账。"""
    result = run_pipeline("whole", rounds=3)
    r1 = result["rounds"][0].ledger.query(cid="c13")[0]
    r2 = result["rounds"][1].ledger.query(cid="c13")[0]
    assert r1.status == "blocked" and r2.status == "updated"
    assert r2.version == 2
    # 第2轮起持续可训练
    assert result["rounds"][2].ledger.query(cid="c13")[0].status == "updated"


def test_exchange_accounting_positive_and_grows_with_candidates():
    """工作进程间交换字节为正，且随候选规模单调增长。"""
    _, _, batches, params = _setup()
    _, snapshots = run_whole_round(1, params, batches)
    dist = run_distributed_round(1, params, batches, "interleaved",
                                 snapshots=snapshots)
    assert dist.exchanged_bytes > 0
    per_cabinet = [e.exchanged_bytes for e in dist.ledger.all()
                   if e.status == "updated"]
    assert all(b > 0 for b in per_cabinet)
    # 大柜（c10，24 对）交换量应大于小柜（c01，2 对）
    big = dist.ledger.query(cid="c10")[0].exchanged_bytes
    small = dist.ledger.query(cid="c01")[0].exchanged_bytes
    assert big > small

"""质检排名与台账测试：同分登记序、版本绑定、台账可检索。"""

from specimen_match.ingest import VersionState, confirm_version
from specimen_match.orchestrator import build_batches, initial_version_states
from specimen_match.ledger import Ledger
from specimen_match.model import init_params
from specimen_match.orchestrator import run_whole_round
from specimen_match.qa import rank_cabinet
from specimen_match.synthetic import build_cabinets, correction_claims_for_c13


def _batches():
    cabinets = build_cabinets()
    states = initial_version_states(cabinets)
    return cabinets, states, build_batches(cabinets, states)


def test_tie_resolved_by_registration_order():
    """c_tie 两个说明特征相同 -> 同分，登记顺序在前的排前面。"""
    cabinets, states, batches = _batches()
    batch = next(b for b in batches if b.cid == "c_tie")
    params = init_params(batch.img.shape[1], batch.txt.shape[1])
    qa = rank_cabinet(params, batch, "test-ckpt-1")
    ranking = qa.img_to_txt["c_tie-s0"]
    assert ranking[0].ref == "c_tie-d0" and ranking[1].ref == "c_tie-d1"
    assert ranking[0].score == ranking[1].score
    # 降序性质
    scores = [x.score for x in ranking]
    assert scores == sorted(scores, reverse=True)


def test_ranking_uses_full_candidate_set_and_stable_order():
    cabinets, states, batches = _batches()
    batch = next(b for b in batches if b.cid == "c05")
    params = init_params(batch.img.shape[1], batch.txt.shape[1])
    qa = rank_cabinet(params, batch, "test-ckpt-2")
    for sid, items in qa.img_to_txt.items():
        assert len(items) == len(batch.descriptions)
        orders = [x.order for x in items]
        # 非同分严格按分；同分按登记序（稳定排序保证）
        for a, b in zip(items, items[1:]):
            assert a.score >= b.score
            if a.score == b.score:
                assert a.order < b.order
        assert sorted(orders) == list(range(len(batch.descriptions)))


def test_blocked_cabinet_qa_marked_not_ranked():
    cabinets, states, batches = _batches()
    batch = next(b for b in batches if b.cid == "c13")
    params = init_params(16, 16)
    qa = rank_cabinet(params, batch, "test-ckpt-3")
    assert qa.blocked and qa.img_to_txt == {}
    assert "矛盾配对" in qa.reason


def test_checkpoint_version_binding_recorded():
    """质检结果显式绑定模型版本与配对版本，撤下版本不会被复用。"""
    cabinets, states, batches = _batches()
    params = init_params(16, 16)
    outcome, _ = run_whole_round(1, params, batches)
    for cid, qa in outcome.qa.items():
        assert qa.checkpoint_version == "r1-whole"
        assert qa.pair_version is not None or qa.blocked

    # c13 更正后质检绑定 v2，v1 已撤下
    confirm_version(states, "c13", 2)
    batches2 = build_batches(cabinets, states,
                             {"c13": correction_claims_for_c13()})
    c13 = next(b for b in batches2 if b.cid == "c13")
    qa = rank_cabinet(outcome.params, c13, "r2-whole")
    assert not qa.blocked and qa.pair_version == 2
    assert states["c13"].active_version == 2
    assert states["c13"].withdrawn_versions == [1]


def test_ledger_records_competing_scope_and_exclusions(tmp_path):
    """台账逐次可查：竞争标本/说明、样本数、未纳入原因。"""
    cabinets, states, batches = _batches()
    params = init_params(16, 16)
    outcome, _ = run_whole_round(1, params, batches)
    ledger = outcome.ledger

    c12 = ledger.query(cid="c12")[0]
    assert c12.status == "updated"
    assert c12.n_specimens == len(c12.competing_specimens)
    assert c12.n_descriptions == len(c12.competing_descriptions)
    assert c12.n_pairs == len(c12.pair_ids)
    excluded_kinds = {e["kind"] for e in c12.excluded}
    assert "invalid_description" in excluded_kinds

    c11 = ledger.query(cid="c11")[0]
    assert c11.status == "skipped"
    assert "1 对有效配对" in c11.reason

    c13 = ledger.query(cid="c13")[0]
    assert c13.status == "blocked" and c13.loss is None

    path = tmp_path / "ledger.jsonl"
    ledger.export_jsonl(str(path))
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == len(ledger.all())
    # 每个可训练柜都有两侧梯度范数
    for e in ledger.all():
        if e.status == "updated":
            assert e.grad_norm_img is not None
            assert e.grad_norm_txt is not None

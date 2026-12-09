"""引擎数学测试：解析梯度有限差分校核 + 微段/归属掩码等价性。"""

import numpy as np

from specimen_match.engine import (
    cabinet_step,
    micro_steps,
    numeric_grad_check,
    scalar_loss,
)
from specimen_match.orchestrator import build_batches, initial_version_states
from specimen_match.model import init_params, sgd_update
from specimen_match.synthetic import build_cabinets


def _first_trainable_batch():
    cabinets = build_cabinets()
    batches = build_batches(cabinets, initial_version_states(cabinets))
    return next(b for b in batches if b.trainable)


def test_numeric_gradient_check():
    """独立有限差分参考与解析梯度一致（差分截断误差量级 ~1e-8）。"""
    batch = _first_trainable_batch()
    params = init_params(batch.img.shape[1], batch.txt.shape[1], seed=7)
    report = numeric_grad_check(params, batch.img, batch.txt, batch.pos,
                                eps=1e-6, probes=8)
    assert report["probes"] == 32
    assert report["max_abs_err"] < 5e-8, report


def test_scalar_loss_matches_step_loss():
    batch = _first_trainable_batch()
    params = init_params(batch.img.shape[1], batch.txt.shape[1], seed=11)
    res = cabinet_step(params, batch.img, batch.txt, batch.pos)
    assert abs(res.loss - scalar_loss(params, batch.img, batch.txt,
                                      batch.pos)) < 1e-14


def test_micro_accumulation_equals_whole_cabinet():
    """多微段累积与整柜一次更新在数学上等价（FP64 偏差 <= 1e-8）。"""
    batch = _first_trainable_batch()
    params = init_params(batch.img.shape[1], batch.txt.shape[1], seed=23)
    whole = cabinet_step(params, batch.img, batch.txt, batch.pos)

    n = len(batch.specimens)
    m = len(batch.descriptions)
    img_owner = np.ones(n, dtype=bool)
    txt_owner = np.ones(m, dtype=bool)
    micro = micro_steps(params, batch.img, batch.txt, batch.pos,
                        img_owner, txt_owner, micro_segments=4)

    assert abs(whole.loss - micro.loss) <= 1e-12
    for k in whole.grads:
        assert np.max(np.abs(whole.grads[k] - micro.grads[k])) <= 1e-10
    assert np.allclose(whole.logits, micro.logits, atol=1e-12)


def test_row_owner_partition_sums_to_full_gradient():
    """交错归属切分：两进程各算自有配对，dPre 求和后线性反向 == 整柜梯度。"""
    from specimen_match.engine import linear_backward
    batch = _first_trainable_batch()
    params = init_params(batch.img.shape[1], batch.txt.shape[1], seed=29)
    whole = cabinet_step(params, batch.img, batch.txt, batch.pos)
    total_pairs = len(batch.pos)

    sum_dpre_i = np.zeros_like(whole.dpre_i)
    sum_dpre_t = np.zeros_like(whole.dpre_t)
    total_loss = 0.0
    total_k = 0
    for w in range(2):
        # 每个进程只持有标本行拥有者所在的配对，但在完整候选上算 dPre
        owned = np.array([(i, j) for i, j in batch.pos
                          if (i % 2 == (w == 0))], dtype=np.int64).reshape(-1, 2)
        res = cabinet_step(params, batch.img, batch.txt, owned,
                           norm_pairs=total_pairs)
        sum_dpre_i += res.dpre_i
        sum_dpre_t += res.dpre_t
        total_loss += res.loss * res.n_pairs
        total_k += res.n_pairs

    assert total_k == total_pairs
    assert abs(total_loss / total_k - whole.loss) <= 1e-12
    assert np.max(np.abs(sum_dpre_i - whole.dpre_i)) <= 1e-12
    assert np.max(np.abs(sum_dpre_t - whole.dpre_t)) <= 1e-12
    merged = linear_backward(params, batch.img, batch.txt,
                             sum_dpre_i, sum_dpre_t)
    for k in whole.grads:
        assert np.max(np.abs(whole.grads[k] - merged[k])) <= 1e-10


def test_empty_worker_contributes_zero_but_denominator_full():
    """工作进程全空：零损失零梯度，但另一进程仍使用整柜候选分母。"""
    batch = _first_trainable_batch()
    params = init_params(batch.img.shape[1], batch.txt.shape[1], seed=31)
    n, m = len(batch.specimens), len(batch.descriptions)
    no_img = np.zeros(n, dtype=bool)
    no_txt = np.zeros(m, dtype=bool)
    empty = cabinet_step(params, batch.img, batch.txt,
                         np.zeros((0, 2), dtype=np.int64), no_img, no_txt)
    assert empty.loss == 0.0 and empty.n_pairs == 0
    assert all(np.all(g == 0.0) for g in empty.grads.values())
    # logits 仍覆盖完整 n×m 候选范围（分母未缩小）
    assert empty.logits.shape == (n, m)


def test_sgd_deterministic_and_loss_decreases():
    """同初始权重多次更新确定可复现，且训练后训练柜损失下降。"""
    batch = _first_trainable_batch()
    p1 = init_params(batch.img.shape[1], batch.txt.shape[1], seed=41)
    p2 = init_params(batch.img.shape[1], batch.txt.shape[1], seed=41)
    l0 = cabinet_step(p1, batch.img, batch.txt, batch.pos).loss
    for _ in range(30):
        r = cabinet_step(p1, batch.img, batch.txt, batch.pos)
        p1 = sgd_update(p1, r.grads)
        r2 = cabinet_step(p2, batch.img, batch.txt, batch.pos)
        p2 = sgd_update(p2, r2.grads)
    assert p1.max_abs_diff(p2) == 0.0
    l1 = cabinet_step(p1, batch.img, batch.txt, batch.pos).loss
    assert l1 < l0

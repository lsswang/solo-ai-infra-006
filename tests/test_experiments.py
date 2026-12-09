"""对照实验测试：单跨进程候选扰动必须联动梯度与质检顺序。"""

from specimen_match.experiments import run_control_experiment, run_scale_measurements


def test_single_cross_process_candidate_perturbation():
    result = run_control_experiment()
    assert result.grad_changed, result.explanation
    assert result.grad_max_abs_delta > 1e-8
    assert result.order_changed, "质检顺序未随候选扰动改变"
    # 至少一处排名差异确实涉及被扰动说明
    assert any(result.perturbed_ref in token for token in result.perturbed_order)


def test_scale_measurements_structure_and_monotonic_bytes():
    rows = run_scale_measurements((4, 8, 14))
    assert [r["n_cabinets"] for r in rows] == [4, 8, 14]
    bytes_seq = [r["exchanged_bytes"] for r in rows]
    assert bytes_seq == sorted(bytes_seq) and bytes_seq[-1] > bytes_seq[0]
    for r in rows:
        assert r["peak_temp_bytes_per_worker"] > 0
        assert r["rss_peak_kb_two_workers"] > 0
        assert r["max_weight_diff"] <= 1e-8
        assert r["max_grad_diff"] <= 1e-8
        assert r["max_loss_abs_diff"] <= 1e-8

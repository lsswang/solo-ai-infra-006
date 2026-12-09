"""一键复现入口：三口径四轮对照、对照实验、规模计量、验收门限与报告。

用法::

    python -m specimen_match.run_all

产出（reports/ 目录）：
  * summary.json        全部量化结论与门限判定
  * ledger_*.jsonl      各口径逐逻辑更新训练账（可人工复核）
  * qa_ranking_*.json   各柜双向质检排名与绑定的模型/配对版本
  * run_notes.md        运行说明：配对目标、初始模型、更新口径、复现方法
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from pathlib import Path

from .experiments import run_control_experiment, run_scale_measurements
from .orchestrator import (
    GIB,
    N_ROUNDS,
    RSS_LIMIT_BYTES,
    TIME_LIMIT_SECONDS,
    TOL,
    run_pipeline,
)

REPORT_DIR = Path(__file__).resolve().parent.parent / "reports"


def _qa_to_jsonable(qa_map: dict) -> dict:
    out = {}
    for cid, qa in qa_map.items():
        out[cid] = {
            "checkpoint_version": qa.checkpoint_version,
            "pair_version": qa.pair_version,
            "blocked": qa.blocked,
            "reason": qa.reason,
            "img_to_txt": {
                sid: [asdict(x) for x in items]
                for sid, items in qa.img_to_txt.items()
            },
            "txt_to_img": {
                did: [asdict(x) for x in items]
                for did, items in qa.txt_to_img.items()
            },
        }
    return out


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict = {"contract": {
        "objective": "同柜确认配对为正例、其余有效标本/说明为竞争候选的双向对称 InfoNCE",
        "initial_model": "FP64 双编码器，Glorot 均匀初始化（种子 20261209），零偏置，tau=0.07",
        "update": "普通 SGD lr=0.05，无动量/权重衰减；逻辑更新=一个柜完整有效候选范围",
        "tolerance_fp64": TOL,
        "rounds": N_ROUNDS,
    }}

    # 预热（不计入三次计时）
    run_pipeline("interleaved", rounds=N_ROUNDS)

    modes = {}
    timed_trials = []
    for mode, kwargs in (
        ("whole", {}),
        ("interleaved", {}),
        ("micro", {"micro_segments": 3}),
    ):
        result = run_pipeline(mode, rounds=N_ROUNDS, **kwargs)
        modes[mode] = result
        last = result["rounds"][-1]
        modes[mode + "_stats"] = {
            "max_weight_diff_vs_whole_per_round": [
                o.max_weight_diff for o in result["rounds"]],
            "max_grad_diff_per_round": [
                o.max_grad_diff for o in result["rounds"]],
            "max_loss_abs_diff_per_round": [
                o.max_loss_abs_diff for o in result["rounds"]],
            "exchanged_bytes_total": sum(o.exchanged_bytes
                                         for o in result["rounds"]),
            "peak_temp_bytes_per_worker": max(o.peak_temp_bytes
                                              for o in result["rounds"]),
            "rss_peak_kb_two_workers": max(o.rss_peak_kb_total
                                           for o in result["rounds"]),
            "wall_seconds": result["wall_seconds"],
        }
        result["rounds"][-1].ledger.export_jsonl(
            str(REPORT_DIR / f"ledger_{mode}.jsonl"))
        with open(REPORT_DIR / f"qa_ranking_{mode}.json", "w",
                  encoding="utf-8") as f:
            json.dump(_qa_to_jsonable(last.qa), f, ensure_ascii=False, indent=2)

    # 三次完整训练+质检计时（预热后），取分布式口径
    for trial in range(3):
        t0 = time.perf_counter()
        r = run_pipeline("interleaved", rounds=N_ROUNDS)
        elapsed = time.perf_counter() - t0
        rss_kb = max(o.rss_peak_kb_total for o in r["rounds"])
        timed_trials.append({
            "trial": trial + 1,
            "elapsed_seconds": elapsed,
            "rss_peak_bytes_two_workers": rss_kb * 1024,
        })

    control = run_control_experiment()
    scale_rows = run_scale_measurements((4, 8, 14))

    # 三口径终轮权重两两一致性
    ref_final = modes["whole"]["rounds"][-1].params
    weight_check = {
        mode: ref_final.max_abs_diff(modes[mode]["rounds"][-1].params)
        for mode in ("interleaved", "micro")
    }
    n_trainable = sum(1 for e in modes["whole"]["rounds"][0].ledger.all()
                      if e.status == "updated")

    summary["dataset"] = {
        "n_cabinets": len(modes["whole"]["cabinets"]),
        "n_trainable_cabinets_round1": n_trainable,
        "max_pairs_per_cabinet": 24,
    }
    summary["weight_consistency_fp64_max_abs_diff"] = weight_check
    summary["control_experiment"] = asdict(control)
    summary["scale_measurements"] = scale_rows
    summary["timed_trials"] = timed_trials
    summary["gates"] = {
        "fp64_diff_le_1e-8": all(v <= TOL for v in weight_check.values()),
        "control_grad_changed": control.grad_changed,
        "control_order_changed": control.order_changed,
        "three_runs_each_le_20s": all(
            t["elapsed_seconds"] <= TIME_LIMIT_SECONDS for t in timed_trials),
        "rss_total_le_1_25GiB": all(
            t["rss_peak_bytes_two_workers"] <= RSS_LIMIT_BYTES
            for t in timed_trials),
        "at_least_12_cabinets": summary["dataset"]["n_cabinets"] >= 12,
        "at_least_12_trainable": n_trainable >= 12,
    }
    summary["observed"] = {
        "max_elapsed_seconds": max(t["elapsed_seconds"] for t in timed_trials),
        "max_rss_ratio_of_limit": max(
            t["rss_peak_bytes_two_workers"] for t in timed_trials)
        / (1.25 * GIB),
    }

    with open(REPORT_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

    print(json.dumps(summary["gates"], ensure_ascii=False, indent=2))
    print("observed:", json.dumps(summary["observed"], ensure_ascii=False))
    print("weight diffs:", weight_check)
    all_pass = all(summary["gates"].values())
    print("OVERALL:", "PASS" if all_pass else "FAIL")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())

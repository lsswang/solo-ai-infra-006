"""验收门限：三次完整训练+质检各 <= 20s，两进程常驻内存峰值合计 <= 1.25 GiB。"""

import os
import time

import pytest

from specimen_match.orchestrator import (
    RSS_LIMIT_BYTES,
    TIME_LIMIT_SECONDS,
    run_pipeline,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("SKIP_MP") == "1",
    reason="多进程测试被环境变量跳过",
)


def test_three_runs_under_time_limit_and_memory_ceiling():
    # 预热（首次 fork/管道/缓存成本不计入三次计量）
    run_pipeline("interleaved", rounds=4)

    timings = []
    rss_peaks = []
    for trial in range(3):
        t0 = time.perf_counter()
        result = run_pipeline("interleaved", rounds=4)
        elapsed = time.perf_counter() - t0
        timings.append(elapsed)
        rss_kb = max(o.rss_peak_kb_total for o in result["rounds"])
        rss_peaks.append(rss_kb * 1024)  # Linux ru_maxrss 单位 KB

    assert all(t <= TIME_LIMIT_SECONDS for t in timings), timings
    assert all(rss <= RSS_LIMIT_BYTES for rss in rss_peaks), rss_peaks
    # 余量留痕：实际峰值相对 1.25 GiB 的占比
    ratio = max(rss_peaks) / RSS_LIMIT_BYTES
    assert ratio < 1.0

"""为所有注册河口批量跑 agentic 管线, 归档到 pipeline_output/runs/.

用途: 给任务控制台 (web_console) 填充多区域分布场, 使其成为真正的
"整片区域污染分布汇报工具". 每个区域独立运行, 单区域失败不影响其余.

运行:
    python -m flotsam_pipeline.batch_regions [--regions yangtze,pearl,...]
                                             [--rounds 3] [--drones 2]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time

from .regions import list_regions


def main():
    parser = argparse.ArgumentParser(description="批量跑多个河口的 agentic 管线")
    parser.add_argument(
        "--regions",
        default=",".join(list_regions()),
        help="逗号分隔的区域键名 (默认全部注册区域)",
    )
    parser.add_argument("--rounds", type=int, default=3, help="自适应轮数 (默认 3)")
    parser.add_argument("--drones", type=int, default=2, help="无人机数 (默认 2)")
    parser.add_argument(
        "--duration", type=float, default=48.0, help="预测时长 h (默认 48)"
    )
    args = parser.parse_args()

    keys = [k.strip() for k in args.regions.split(",") if k.strip()]
    results: list[tuple[str, bool, float]] = []

    print(f"批量运行 {len(keys)} 个区域: {', '.join(keys)}")
    print("=" * 60)

    for key in keys:
        t0 = time.time()
        print(f"\n>>> [{key}] 开始 ...")
        cmd = [
            sys.executable,
            "-m",
            "flotsam_pipeline.run_pipeline",
            "--region",
            key,
            "--rounds",
            str(args.rounds),
            "--drones",
            str(args.drones),
            "--duration",
            str(args.duration),
        ]
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=600
            )
            ok = proc.returncode == 0
            dt = time.time() - t0
            results.append((key, ok, dt))
            tail = (proc.stdout or "").strip().splitlines()
            last = tail[-1] if tail else "(无输出)"
            print(f"    {'✅' if ok else '❌'} [{key}] {dt:.1f}s — {last}")
            if not ok:
                err = (proc.stderr or "").strip().splitlines()
                print(f"    stderr 尾部: {err[-1] if err else '(空)'}")
        except subprocess.TimeoutExpired:
            results.append((key, False, time.time() - t0))
            print(f"    ⏱️ [{key}] 超时 (>600s)")

    print("\n" + "=" * 60)
    print("批量运行汇总:")
    n_ok = sum(1 for _, ok, _ in results if ok)
    for key, ok, dt in results:
        print(f"  {'✅' if ok else '❌'} {key:<14} {dt:6.1f}s")
    print(f"\n成功 {n_ok}/{len(results)}")
    sys.exit(0 if n_ok == len(results) else 1)


if __name__ == "__main__":
    main()

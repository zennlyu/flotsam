"""为所有注册河口批量跑 agentic 管线, 归档到 pipeline_output/runs/.

用途: 给任务控制台 (web_console) 填充多区域分布场, 使其成为真正的
"整片区域污染分布汇报工具". 每个区域独立运行, 单区域失败不影响其余.

运行:
    python -m flotsam_pipeline.batch_regions [--regions yangtze,pearl,...]
                                             [--rounds 3] [--drones 2]

--json: 汇总行之后在 stdout 最后一行打印机器可读的批量摘要 JSON
(每区域 ok/耗时/run_key/关键数值), 供 agentic 编排器解析 —
子进程以 --json 运行, 其末行 JSON 被聚合进批量摘要.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

from .regions import list_regions

# --json 批量摘要契约 (stdout 末行单行 JSON, 见 docs/contracts.md)
BATCH_SUMMARY_SCHEMA = "flotsam.batch-summary/v1"


def _parse_child_summary(stdout: str) -> dict | None:
    """从子进程 stdout 末行解析 run_pipeline --json 摘要 (失败返回 None)."""
    lines = [ln for ln in (stdout or "").strip().splitlines() if ln.strip()]
    if not lines:
        return None
    try:
        payload = json.loads(lines[-1])
    except (json.JSONDecodeError, ValueError):
        return None
    return payload if isinstance(payload, dict) and "status" in payload else None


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
    parser.add_argument(
        "--json",
        action="store_true",
        help=(
            "汇总之后在 stdout 最后一行打印机器可读的批量摘要 JSON "
            "(每区域 ok/耗时/run_key/关键数值), 供 agentic 编排器解析."
        ),
    )
    args = parser.parse_args()

    keys = [k.strip() for k in args.regions.split(",") if k.strip()]
    results: list[dict] = []

    print(f"批量运行 {len(keys)} 个区域: {', '.join(keys)}")
    print("=" * 60)

    t_batch = time.time()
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
        if args.json:
            cmd.append("--json")  # 子进程末行输出机器可读摘要, 供聚合
        entry: dict = {"region": key, "ok": False, "duration_s": 0.0}
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            ok = proc.returncode == 0
            dt = time.time() - t0
            entry["ok"] = ok
            entry["duration_s"] = round(dt, 1)
            tail = (proc.stdout or "").strip().splitlines()
            last = tail[-1] if tail else "(无输出)"
            summary = _parse_child_summary(proc.stdout) if ok else None
            if summary is not None:
                entry["run_key"] = summary.get("run_key")
                entry["summary"] = summary.get("summary")
                entry["recovery"] = summary.get("recovery")
                # 人类可读行显示 run_key, 不显示裸 JSON
                last = f"run_key={summary.get('run_key')}"
            print(f"    {'✅' if ok else '❌'} [{key}] {dt:.1f}s — {last}")
            if not ok:
                err = (proc.stderr or "").strip().splitlines()
                entry["error"] = err[-1] if err else (last if tail else "unknown")
                print(f"    stderr 尾部: {err[-1] if err else '(空)'}")
        except subprocess.TimeoutExpired:
            entry["duration_s"] = round(time.time() - t0, 1)
            entry["error"] = "timeout (>600s)"
            print(f"    ⏱️ [{key}] 超时 (>600s)")
        results.append(entry)

    print("\n" + "=" * 60)
    print("批量运行汇总:")
    n_ok = sum(1 for r in results if r["ok"])
    for r in results:
        print(
            f"  {'✅' if r['ok'] else '❌'} {r['region']:<14} {r['duration_s']:6.1f}s"
        )
    print(f"\n成功 {n_ok}/{len(results)}")

    if args.json:
        print(
            json.dumps(
                {
                    "schema": BATCH_SUMMARY_SCHEMA,
                    "status": "ok" if n_ok == len(results) else "partial",
                    "n_ok": n_ok,
                    "n_total": len(results),
                    "duration_s": round(time.time() - t_batch, 1),
                    "runs": results,
                },
                ensure_ascii=False,
            )
        )

    sys.exit(0 if n_ok == len(results) else 1)


if __name__ == "__main__":
    main()

# cnn/eval_value.py
"""在指定数据上评测价值网权重（可一次对比多个 checkpoint）。

为什么需要它
============
训练脚本里的 ``--baseline`` 只能在同一份验证集上比，而那份验证集往往**被基线模型
训练过**（例如 value_v4 的训练集里就包含 r1_a/b/c 的 SGF），比较结果会偏向基线。
所以真正的判断要在一批"两个模型都没见过"的数据上做——比如刚采完的 r2。

用法
====
    # r2 是 v4/v5 都没见过的新数据，这才是干净的测试集
    python cnn/eval_value.py --dirs cnn/runs/selfplay/r2 ^
        --models cnn/runs/value_v4/best_value.pt cnn/runs/value_v5/best_value.pt

    # 只看整体，不看校准分组
    python cnn/eval_value.py --dirs cnn/runs/selfplay/r2 --models ... --no-lead

指标
====
    brier   (P(胜)-P(负) 与 z 的均方误差，越低越好)
    acc     三类分类准确率
    领先P(胜)  黑方行棋、白方预备子用完、已吃 k 子时，网络给黑方的胜率
              （这才是"敢不敢赢"的直接读数）
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cnn.train_value_sp import calibration_groups, evaluate_baseline
from self_play import load_games


def load_positions(dirs) -> tuple[np.ndarray, np.ndarray]:
    xs, zs = [], []
    for d in dirs:
        p = load_games(Path(d), drop_unfinished=True, drop_fast=0)
        xs.append(p["planes"])
        zs.append(p["z"])
        print(f"[load] {d}: {len(p['z'])} 个样本")
    x = np.concatenate(xs)
    z = np.concatenate(zs)
    y = (np.rint(z).astype(np.int64) + 1)          # -1/0/+1 -> 0/1/2
    return x, y


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="评测价值网权重（支持多模型对比）")
    ap.add_argument("--dirs", nargs="+", required=True,
                    help="self_play 的 out-dir（建议用模型没训过的那批）")
    ap.add_argument("--models", nargs="+", required=True,
                    help="一个或多个 .pt 权重")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-lead", action="store_true", help="不打印校准分组")
    args = ap.parse_args(argv)

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device))

    x, y = load_positions(args.dirs)
    counts = np.bincount(y, minlength=3)
    print(f"样本 {len(y)}   类别 负/和/胜 = {counts.tolist()}"
          f"（和棋 {counts[1] / max(1, len(y)):.1%}）")

    calib = calibration_groups(x)
    groups = calib["by_capture_black_to_move"]
    print(f"校准分组: " + "  ".join(f"吃{k}={int(v.sum())}" for k, v in groups.items()))

    rows = []
    for path in args.models:
        m = Path(path)
        if not m.is_file():
            print(f"[skip] 找不到 {m}")
            continue
        r = evaluate_baseline(m, x, y, calib, device)
        rows.append((m.parent.name or str(m), r))

    width = max((len(n) for n, _ in rows), default=10)
    print(f"\n{'模型':<{width}}  {'brier':>8}  {'acc':>8}  "
          + "  ".join(f"吃{k}" for k in groups))
    print("-" * (width + 28 + 6 * len(groups)))
    for name, r in rows:
        lead = "  ".join(f"{r['lead'][k]['p_win']:.3f}" if k in r["lead"] else "  -  "
                         for k in groups)
        print(f"{name:<{width}}  {r['brier_v']:8.4f}  {r['acc']:8.4f}  {lead}")

    if not args.no_lead and rows:
        print("\n各组『实际胜率』（同一批数据，所有模型共用）:")
        for k in groups:
            n = int(groups[k].sum())
            actual = float((y[groups[k]] == 2).mean())
            print(f"  吃{k:>2}/11  n={n:5d}  实际黑方胜率={actual:.3f}")

    if len(rows) >= 2:
        best = min(rows, key=lambda t: t[1]["brier_v"])
        print(f"\n按 brier 最好: {best[0]}  ({best[1]['brier_v']:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

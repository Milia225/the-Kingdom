# cnn/clean_selfplay.py
"""自对弈数据清洗：给每个样本算权重、去重、按局划分，产出「索引 + 报告」。

设计原则
========
* **不改原始 npz**：只记录\"保留了哪些样本、各自权重多少\"。清洗规则随时可改，
  重跑是秒级，不需要重新采样、也不需要重新落盘几十 MB。
* 训练脚本拿 `index.npz` 里的 `(game, sample, w, split)` 去取样本即可。

清洗规则（编号与讨论时一致）
============================
R0 基线：`load_games(drop_unfinished=True)` 丢掉 max_plies 截断局；`--drop-fast`
        可以丢掉访问数过少的手（策略训练建议 1，价值训练建议 0）。
R1 按局封顶：`w = min(1, cap / 该局手数)`，防止长和棋局靠\"手数多\"刷样本量。
R2 假和棋降权：**只对和棋局**，按 `d = |q_root - 0.5|` 分三档
        d < tier0 -> w0 ；tier0 <= d < tier1 -> w1 ；d >= tier1 -> w2
        默认 (0.10, 0.20) -> (1.0, 0.5, 0.2)。
        依据：q_root 校准良好（AUC 0.937，分桶实际胜率 5%/20%/44%/83%/95%），
        所以 |Q-0.5| 是可信的\"引擎置信度\"。
R3 去重：同局内按 6 个平面（盘面/白子/有效点/行棋方/预备子/吃子数）判重。
        原平面 6（无吃子手数，每手必变）已从编码里删除，不再存在。
        另：新规则（NO_CAPTURE_IS_WIN=False）下，旧 manifest 中 reason == "no_capture_100"
        的对局会在 load_games 阶段被过滤（旧规则算黑胜、新规则不算）。
R4 划分：按局划分；并额外报告\"训练集 / 验证集局面重叠率\"——开局高度雷同会让
        验证集被污染，这是 best_epoch=1 这类过拟合症状的常见来源。

产物（默认 cnn/runs/clean/<name>/）
===================================
    index.npz          game, sample, w, split     （保留下来的样本）
    clean_report.json  所有统计数字与输入文件指纹
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from self_play import load_games
from cnn.encoding import NUM_PLANES

#: 不同 out_dir 的局号会重复（都从 1 开始），拼接时按这个步长错开
GAME_STRIDE = 10 ** 6


def load_reason_map(out_dir: Path) -> dict[int, dict]:
    """从 manifest.jsonl 里读每局的结束原因等元信息。"""
    path = out_dir / "manifest.jsonl"
    info: dict[int, dict] = {}
    if not path.is_file():
        return info
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
            info[int(d["game"])] = d
        except (ValueError, KeyError):
            continue
    return info


def tier_weights(d: np.ndarray, tiers: tuple[float, float],
                 weights: tuple[float, float, float]) -> np.ndarray:
    """按 |Q-0.5| 给和棋样本分三档权重。"""
    t0, t1 = tiers
    out = np.full(d.shape, weights[2], dtype=np.float32)
    out[d < t1] = weights[1]
    out[d < t0] = weights[0]
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="自对弈数据清洗（出权重 + 索引 + 报告）")
    parser.add_argument("--dirs", nargs="+", required=True,
                        help="self_play 的 out-dir，可给多个（如 r1_a r1_b r1_c r2）")
    parser.add_argument("--out", default=None,
                        help="输出目录；默认 cnn/runs/clean/<第一个目录名>")
    parser.add_argument("--drop-fast", type=int, default=0,
                        help="丢掉 visits < N 的手（策略建议 1，价值建议 0）")
    parser.add_argument("--cap", type=int, default=60,
                        help="R1 按局封顶：w = min(1, cap / 该局手数)")
    parser.add_argument("--draw-tiers", type=float, nargs=2, default=[0.10, 0.20],
                        help="R2 假和棋分档阈值（默认 0.10 0.20）")
    parser.add_argument("--draw-weights", type=float, nargs=3, default=[1.0, 0.5, 0.2],
                        help="R2 三档权重（默认 1.0 0.5 0.2）")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    dirs = [Path(d) for d in args.dirs]
    out_dir = Path(args.out) if args.out else Path("cnn") / "runs" / "clean" / dirs[0].name
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------ 读取 + 拼接
    planes_parts, z_parts, q_parts, gid_parts, ply_parts, visit_parts = [], [], [], [], [], []
    reasons: list[str] = ["?"]
    reason_of_game: dict[int, str] = {}
    inputs = []

    for k, directory in enumerate(dirs):
        if not directory.is_dir():
            raise FileNotFoundError(f"目录不存在: {directory}")
        data = load_games(directory, drop_unfinished=True, drop_fast=args.drop_fast)
        n = len(data["z"])
        if n == 0:
            print(f"[skip] {directory} 没有可用样本")
            continue

        meta = load_reason_map(directory)
        gid = data["game"].astype(np.int64) + k * GAME_STRIDE
        for g in np.unique(gid):
            raw = int(g - k * GAME_STRIDE)
            reason = meta.get(raw, {}).get("reason", "unknown")
            if reason not in reasons:
                reasons.append(reason)
            reason_of_game[int(g)] = reason

        planes_parts.append(data["planes"])
        z_parts.append(data["z"])
        q_parts.append(data["q_root"])
        gid_parts.append(gid)
        ply_parts.append(data["ply"].astype(np.int32))
        visit_parts.append(data["visits"].astype(np.int32))

        mtimes = {}
        manifest = directory / "manifest.jsonl"
        if manifest.is_file():
            mtimes["manifest_mtime"] = time.strftime(
                "%Y-%m-%d %H:%M:%S", time.localtime(manifest.stat().st_mtime))
        inputs.append({"dir": str(directory), "samples": int(n),
                       "games": int(len(np.unique(data["game"]))), **mtimes})
        print(f"[load] {directory}: {len(np.unique(data['game']))} 局 / {n} 个样本")

    if not planes_parts:
        print("没有可用数据")
        return 1

    planes = np.concatenate(planes_parts)
    z = np.concatenate(z_parts)
    q = np.concatenate(q_parts)
    gid = np.concatenate(gid_parts)
    ply = np.concatenate(ply_parts)
    visits = np.concatenate(visit_parts)
    n_all = len(z)

    # ------------------------------------------------ R3 去重（同局内，按当前 6 个平面判重）
    board_keys = planes[:, 0:NUM_PLANES]
    keep = np.ones(n_all, dtype=bool)
    _, inv = np.unique(gid, return_inverse=True)
    for gi in range(inv.max() + 1):
        idx = np.flatnonzero(inv == gi)
        seen: set[bytes] = set()
        for i in idx:
            key = board_keys[i].tobytes()
            if key in seen:
                keep[i] = False
            else:
                seen.add(key)
    dup_rate = 1.0 - keep.mean() if n_all else 0.0

    # ------------------------------------------------ R1 + R2 权重
    ug, inv_all = np.unique(gid, return_inverse=True)
    counts = np.bincount(inv_all)
    w = np.minimum(1.0, float(args.cap) / counts[inv_all]).astype(np.float32)

    is_draw = (z == 0)
    tiers = tuple(float(x) for x in args.draw_tiers)
    dw = tier_weights(np.abs(q - 0.5), tiers, tuple(float(x) for x in args.draw_weights))
    w = np.where(is_draw, w * dw, w).astype(np.float32)

    # ------------------------------------------------ R4 按局划分
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(ug))
    n_val = max(1, int(round(len(ug) * args.val_ratio))) if len(ug) > 1 else 0
    val_games = set(ug[order[:n_val]].tolist())
    is_val = np.isin(gid, np.fromiter(val_games, dtype=np.int64, count=len(val_games))) \
        if val_games else np.zeros(n_all, dtype=bool)

    # 训练/验证局面重叠率（只在保留下来的样本上算）
    train_idx = np.flatnonzero(keep & ~is_val)
    val_idx = np.flatnonzero(keep & is_val)
    train_keys = {board_keys[i].tobytes() for i in train_idx}
    overlap = sum(1 for i in val_idx if board_keys[i].tobytes() in train_keys)
    overlap_rate = overlap / len(val_idx) if len(val_idx) else 0.0

    # ------------------------------------------------ 统计
    keep_z = z[keep]
    keep_w = w[keep]
    reason_arr = np.array([reason_of_game.get(int(g), "?") for g in gid])

    def share(mask: np.ndarray) -> float:
        total = keep_w.sum()
        return float(keep_w[mask].sum() / total) if total else 0.0

    by_reason = {}
    for reason in reasons:
        gmask = reason_arr == reason
        if not gmask.any():
            continue
        by_reason[reason] = {
            "games": len(np.unique(gid[gmask])),
            "samples_raw": int(gmask.sum()),
            "samples_kept": int((gmask & keep).sum()),
            "weight_sum": float(keep_w[gmask[keep]].sum()),
        }

    draw_mask = is_draw[keep]
    d_keep = np.abs(q[keep] - 0.5)
    tier_of = np.where(d_keep < tiers[0], 0,
                       np.where(d_keep < tiers[1], 1, 2))
    tier_counts = [int(((draw_mask) & (tier_of == t)).sum()) for t in range(3)]

    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "inputs": inputs,
        "rules": {
            "drop_fast": args.drop_fast,
            "cap": args.cap,
            "draw_tiers": list(tiers),
            "draw_weights": list(args.draw_weights),
            "val_ratio": args.val_ratio,
            "seed": args.seed,
            "dedupe": "同局内按 planes[0:6] 判定（6 平面编码，无无吃子手数平面）",
        },
        "totals": {
            "games": int(len(ug)),
            "samples_raw": int(n_all),
            "samples_kept": int(keep.sum()),
            "duplicate_rate": round(float(dup_rate), 4),
            "train_games": int(len(ug) - len(val_games)),
            "val_games": int(len(val_games)),
            "train_samples": int(len(train_idx)),
            "val_samples": int(len(val_idx)),
        },
        "by_reason": by_reason,
        "draw": {
            "samples_raw": int(is_draw.sum()),
            "samples_kept": int(draw_mask.sum()),
            "tier_counts": tier_counts,
            "tier_weights": list(args.draw_weights),
            "effective_mass": float(keep_w[draw_mask].sum()),
            "share_before_weights": round(float(is_draw[keep].mean()), 4),
            "share_after_weights": round(share(draw_mask), 4),
        },
        "decisive": {
            "samples_kept": int((~draw_mask).sum()),
            "effective_mass": float(keep_w[~draw_mask].sum()),
            "share_after_weights": round(share(~draw_mask), 4),
        },
        "leakage": {
            "val_samples": int(len(val_idx)),
            "overlap_with_train": int(overlap),
            "overlap_rate": round(float(overlap_rate), 4),
        },
        "weight": {
            "mean": round(float(keep_w.mean()), 4),
            "min": round(float(keep_w.min()), 4),
            "max": round(float(keep_w.max()), 4),
        },
    }

    np.savez_compressed(
        out_dir / "index.npz",
        game=gid[keep].astype(np.int64),
        sample=np.flatnonzero(keep).astype(np.int64),
        w=keep_w,
        split=is_val[keep].astype(np.int8),
    )
    (out_dir / "clean_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # ------------------------------------------------ 打印
    t = report["totals"]
    print("\n=== 清洗结果 ===")
    print(f"局数       : {t['games']}（训练 {t['train_games']} / 验证 {t['val_games']}）")
    print(f"样本       : {t['samples_raw']} -> 保留 {t['samples_kept']}"
          f"（去重 {t['duplicate_rate']:.1%}）")
    print(f"和棋类占比 : 去重后 {report['draw']['share_before_weights']:.1%}"
          f" -> 加权后 {report['draw']['share_after_weights']:.1%}")
    print(f"  三档样本 : d<{tiers[0]:.2f}: {tier_counts[0]}  "
          f"{tiers[0]:.2f}~{tiers[1]:.2f}: {tier_counts[1]}  "
          f">={tiers[1]:.2f}: {tier_counts[2]}")
    print(f"  权重     : {args.draw_weights}")
    print(f"样本权重   : 均值 {report['weight']['mean']}  "
          f"范围 [{report['weight']['min']}, {report['weight']['max']}]")
    print(f"训练/验证局面重叠率: {report['leakage']['overlap_rate']:.1%}"
          f"（{overlap}/{len(val_idx)}）")
    print("\n按结束方式:")
    for reason, row in report["by_reason"].items():
        print(f"  {reason:16s} 局 {row['games']:4d}  样本 {row['samples_raw']:6d}"
              f" -> {row['samples_kept']:6d}  有效质量 {row['weight_sum']:9.1f}")
    print(f"\n产物: {out_dir / 'index.npz'}\n      {out_dir / 'clean_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

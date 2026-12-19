# cnn/train_value_sp.py
"""用**清洗过的自对弈数据**训练价值网络（3 类：负 / 和 / 胜，行棋方视角）。

与 ``cnn/train_value.py`` 的区别
================================
* 数据源不是 SGF，而是 ``self_play.py`` 落盘的 npz（含 z、q_root、visits）；
* 训练样本和权重来自 ``cnn/clean_selfplay.py`` 产出的 ``index.npz``：
  只保留清洗后的样本，并按 ``w`` 加权（假和棋降权、按局封顶）；
* 所以这里**不需要** ``--class-weight``：和棋类被压扁的问题已经在权重里处理了。
  硬塞 ``inv`` 反而会把刚压下去的“和”又抬起来。

必须保持一致的约定
==================
``index.npz`` 的 ``sample`` 是**按 ``--dirs`` 顺序拼接后的全局下标**，所以本脚本的
``--dirs`` 必须与清洗时**完全相同的顺序**、相同的 ``--drop-fast``，否则权重会错位。
脚本会校验局数，不匹配直接报错。

产物（默认 cnn/runs/value_v5/）
==============================
    best_value.pt / last_value.pt / history.csv / metrics.json / results.json
    calibration.json    —— 按吃子数、按手数的校准表（这才是判断“敢不敢赢”的指标）
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cnn.dataset import mirror_planes
from cnn.encoding import NUM_PLANES
from cnn.value_model import (
    KingdomValueNet, NUM_VALUE_CLASSES, VALUE_DRAW, VALUE_LOSS, VALUE_WIN,
    count_parameters,
)
from self_play import load_games

CLASS_NAMES = ("负", "和", "胜")


# ---------------------------------------------------------------- 基础工具
def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def json_safe(value):
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


class ValueDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, w: np.ndarray):
        self.x = torch.from_numpy(np.ascontiguousarray(x))
        self.y = torch.from_numpy(np.ascontiguousarray(y))
        self.w = torch.from_numpy(np.ascontiguousarray(w))

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        return self.x[i], self.y[i], self.w[i]


def weighted_ce(logits: torch.Tensor, target: torch.Tensor,
                weight: torch.Tensor) -> torch.Tensor:
    """按样本权重加权的分类交叉熵（softmax + CE，只是多乘了一个权重）。"""
    per_sample = F.cross_entropy(logits, target, reduction="none")
    return (per_sample * weight).sum() / weight.sum().clamp(min=1e-8)


# ---------------------------------------------------------------- 校准分组
def calibration_groups(x: np.ndarray) -> dict:
    """把局面按「黑方已吃子数」「手数」分组，用于看价值网敢不敢赢、准不准。"""
    cap = np.rint(x[:, 5, 0, 0] * 11.0).astype(int)      # 黑方已吃子数
    reserve = x[:, 4, 0, 0] * 15.0                       # 白方预备子
    is_black = x[:, 3, 0, 0] > 0.5                       # 行棋方是否为黑
    # 原平面 6（无吃子手数）已删除，不再有 ply 字段；校准分组只用吃子数/预备子/行棋方
    by_cap = {}
    # 只统计「黑方行棋、白方预备子用完」的终盘局面：这正是“领先该不该赢”的区段
    for c in range(6, 12):
        sel = is_black & (reserve < 0.5) & (cap == c)
        if sel.sum() >= 20:
            by_cap[str(c)] = sel
    return {"by_capture_black_to_move": by_cap,
            "capture": cap, "is_black": is_black, "reserve": reserve}


@torch.no_grad()
def evaluate(model, loader, device, calib_groups, x_val, y_val) -> dict:
    """无权重指标（与旧脚本可比）+ 校准分组。"""
    model.eval()
    total_loss = 0.0
    correct = total = 0
    brier_sum = 0.0
    per_correct = np.zeros(NUM_VALUE_CLASSES, dtype=np.int64)
    per_total = np.zeros(NUM_VALUE_CLASSES, dtype=np.int64)
    pred_counts = np.zeros(NUM_VALUE_CLASSES, dtype=np.int64)
    proba_all = np.zeros((len(x_val), NUM_VALUE_CLASSES), dtype=np.float32)

    offset = 0
    for x, y, _w in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += F.cross_entropy(logits, y).item() * y.size(0)
        pred = logits.argmax(1)
        correct += (pred == y).sum().item()
        proba = F.softmax(logits, dim=1)
        v_pred = proba[:, VALUE_WIN] - proba[:, VALUE_LOSS]
        v_true = y.float() - 1.0
        brier_sum += ((v_pred - v_true) ** 2).sum().item()

        pn = proba.cpu().numpy()
        proba_all[offset:offset + y.size(0)] = pn
        offset += y.size(0)

        cn = y.cpu().numpy()
        nn_ = pred.cpu().numpy()
        for k in range(NUM_VALUE_CLASSES):
            per_total[k] += int((cn == k).sum())
            per_correct[k] += int(((cn == k) & (nn_ == k)).sum())
        pred_counts += np.bincount(nn_, minlength=NUM_VALUE_CLASSES)
        total += y.size(0)

    recall = {name: (per_correct[k] / per_total[k] if per_total[k] else float("nan"))
              for k, name in enumerate(CLASS_NAMES)}

    # ---- 校准分组：P(胜) vs 实际胜率
    lead = {}
    for cap_key, sel in calib_groups["by_capture_black_to_move"].items():
        p_win = float(proba_all[sel, VALUE_WIN].mean())
        actual = float((y_val[sel] == VALUE_WIN).mean())
        lead[cap_key] = {"n": int(sel.sum()), "p_win": round(p_win, 4),
                         "actual": round(actual, 4),
                         "gap": round(p_win - actual, 4)}

    return {
        "loss": total_loss / max(total, 1),
        "acc": correct / max(total, 1),
        "brier_v": brier_sum / max(total, 1),
        "recall": recall,
        "label_counts": per_total.tolist(),
        "pred_counts": pred_counts.tolist(),
        "lead": lead,
        "proba": proba_all,
    }


@torch.no_grad()
def evaluate_baseline(path: Path, x_val, y_val, calib_groups, device,
                      batch: int = 512) -> dict:
    """在同一份验证集上评测一个旧 checkpoint，用于 v4 vs v5 的直接对比。"""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    conv = sorted((k for k in state if k.startswith("convs.") and k.endswith(".weight")),
                  key=lambda s: int(s.split(".")[1]))
    in_planes = int(state[conv[0]].shape[1])
    if in_planes != x_val.shape[1]:
        raise ValueError(
            f"baseline 的输入平面数 {in_planes} 与当前验证集 {x_val.shape[1]} 不一致："
            f"旧 7 平面权重（v4/v7 等）不能直接与 6 平面新编码在同一验证集上对比")
    net = KingdomValueNet(
        in_planes=in_planes,
        channels=tuple(int(state[k].shape[0]) for k in conv),
        hidden=int(state["fc1.weight"].shape[0]),
    )
    net.load_state_dict(state)
    net.to(device).eval()

    proba = np.zeros((len(x_val), NUM_VALUE_CLASSES), dtype=np.float32)
    for s in range(0, len(x_val), batch):
        e = min(s + batch, len(x_val))
        proba[s:e] = torch.softmax(
            net(torch.from_numpy(x_val[s:e]).to(device)), 1).cpu().numpy()

    y = torch.from_numpy(y_val)
    logp = torch.log(torch.from_numpy(proba).clamp(min=1e-12))
    loss = float(-logp.gather(1, y.unsqueeze(1)).mean())
    v = proba[:, VALUE_WIN] - proba[:, VALUE_LOSS]
    brier = float(((v - (y_val.astype(np.float32) - 1.0)) ** 2).mean())
    acc = float((proba.argmax(1) == y_val).mean())
    lead = {}
    for cap_key, sel in calib_groups["by_capture_black_to_move"].items():
        lead[cap_key] = {"n": int(sel.sum()),
                         "p_win": round(float(proba[sel, VALUE_WIN].mean()), 4),
                         "actual": round(float((y_val[sel] == VALUE_WIN).mean()), 4)}
    return {"loss": loss, "acc": acc, "brier_v": brier, "lead": lead}


# ---------------------------------------------------------------- 数据准备
def load_clean_data(dirs, index_path: Path, drop_fast: int):
    data = load_games_multi(dirs, drop_fast=drop_fast)
    idx = np.load(index_path)
    keep = idx["sample"].astype(np.int64)
    w = idx["w"].astype(np.float32)
    split = idx["split"].astype(np.int8)

    n = len(data["z"])
    if keep.size == 0:
        raise RuntimeError("index.npz 里没有样本")
    if keep.max() >= n:
        raise RuntimeError(
            f"index.npz 的下标越界（max={keep.max()}，数据只有 {n} 个样本）："
            f"--dirs / --drop-fast 与清洗时不一致？")
    n_games_data = len(np.unique(data["game"]))
    n_games_index = len(np.unique(idx["game"]))
    if n_games_data != n_games_index:
        raise RuntimeError(
            f"局数不一致（数据 {n_games_data} vs 索引 {n_games_index}）："
            f"--dirs / --drop-fast 与清洗时不一致？")

    x = data["planes"][keep]
    z = data["z"][keep]
    y = (np.rint(z).astype(np.int64) + 1)          # -1/0/+1 -> 0/1/2
    return x, y, z, w, split, data


def load_games_multi(dirs, drop_fast: int) -> dict:
    parts = []
    for ki, d in enumerate(dirs):
        p = load_games(Path(d), drop_unfinished=True, drop_fast=drop_fast)
        p["game"] = p["game"].astype(np.int64) + ki * 10 ** 6
        parts.append(p)
        print(f"[load] {d}: {len(p['z'])} 个样本")
    if not parts:
        raise RuntimeError("没有可用的数据目录")
    merged = {}
    for key in parts[0]:
        merged[key] = np.concatenate([p[key] for p in parts], axis=0)
    return merged


# ---------------------------------------------------------------- 主流程
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="用清洗过的自对弈数据训练价值网络（3 类 CE + 样本权重）")
    parser.add_argument("--dirs", nargs="+", required=True,
                        help="self_play 的 out-dir，顺序必须与清洗时一致")
    parser.add_argument("--index", type=Path,
                        default=ROOT / "cnn" / "runs" / "clean" / "r1" / "index.npz")
    parser.add_argument("--drop-fast", type=int, default=0,
                        help="必须与清洗时一致（价值训练默认 0）")
    parser.add_argument("--out-dir", type=Path,
                        default=ROOT / "cnn" / "runs" / "value_v5")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--num-layers", type=int, default=5)
    parser.add_argument("--aug-copies", type=int, default=4)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--select-metric", choices=("wbrier", "brier", "acc", "loss"),
                        default="wbrier",
                        help="wbrier=按样本权重加权的 brier（偏向胜负局面，推荐）")
    parser.add_argument("--init-from", type=Path, default=None,
                        help="可选：从已有价值网 checkpoint 初始化模型权重"
                             "（如 v7 切片迁移后的 6 平面权重）；不继承 epoch/早停状态")
    parser.add_argument("--baseline", type=Path, default=None,
                        help="可选：在同一验证集上对比一个旧权重，如 value_v4/best_value.pt")
    parser.add_argument("--max-positions", type=int, default=0,
                        help="调试用：只取 N 个样本（会破坏划分，别用于正式训练）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device))

    # ------------------------------------------------ 数据
    x, y, z, w, split, raw = load_clean_data(args.dirs, args.index, args.drop_fast)
    if args.max_positions:
        sel = np.random.default_rng(args.seed).permutation(len(y))[:args.max_positions]
        x, y, z, w, split = x[sel], y[sel], z[sel], w[sel], split[sel]

    tr = split == 0
    va = split == 1
    x_tr, y_tr, w_tr = x[tr], y[tr], w[tr]
    x_va, y_va = x[va], y[va]
    if len(y_tr) == 0 or len(y_va) == 0:
        raise RuntimeError("训练集或验证集为空，检查 index.npz 的 split")

    if not args.no_augment and args.aug_copies > 1:
        copies = max(1, min(args.aug_copies, 4))
        xs, ys, ws = [x_tr], [y_tr], [w_tr]
        for k in range(1, copies):
            xs.append(mirror_planes(x_tr, k))
            ys.append(y_tr)
            ws.append(w_tr)
        x_tr, y_tr, w_tr = np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)

    train_loader = DataLoader(ValueDataset(x_tr, y_tr, w_tr),
                              batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(ValueDataset(x_va, y_va, np.ones(len(y_va), dtype=np.float32)),
                            batch_size=args.batch_size, shuffle=False)

    calib = calibration_groups(x_va)
    counts_tr = np.bincount(y_tr, minlength=NUM_VALUE_CLASSES)
    counts_va = np.bincount(y_va, minlength=NUM_VALUE_CLASSES)

    print(f"\n=== dataset ===")
    print(f"train {int(tr.sum())} 样本（增强后 {len(y_tr)}） / val {int(va.sum())} 样本")
    print("train 类别: " + "  ".join(f"{n}={int(c)}" for n, c in zip(CLASS_NAMES, counts_tr)))
    print("val   类别: " + "  ".join(f"{n}={int(c)}" for n, c in zip(CLASS_NAMES, counts_va)))
    print(f"权重: 均值 {float(w_tr.mean()):.3f}  范围 [{float(w_tr.min()):.3f}, {float(w_tr.max()):.3f}]")
    print(f"val 校准分组（黑方行棋、终盘）: "
          + "  ".join(f"吃{k}={int(v.sum())}"
                      for k, v in calib["by_capture_black_to_move"].items()))

    # ------------------------------------------------ 模型
    model = KingdomValueNet(num_layers=args.num_layers, dropout=args.dropout).to(device)
    if args.init_from is not None:
        init_path = Path(args.init_from)
        if not init_path.is_file():
            raise FileNotFoundError(f"--init-from 指定的权重不存在: {init_path}")
        ckpt = torch.load(init_path, map_location="cpu", weights_only=False)
        state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
        ch = int(state["convs.0.weight"].shape[1]) if "convs.0.weight" in state else -1
        if ch != NUM_PLANES:
            raise ValueError(
                f"--init-from 的输入通道数 {ch} != 当前 NUM_PLANES={NUM_PLANES}；"
                f"旧 7 平面权重请先用 tools/slice_planes.py 切片迁移到 6 平面")
        model.load_state_dict(state)
        print(f"[init] 从 {init_path} 加载模型权重（输入通道 {ch}）")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)
    print(f"\nvalue net: layers={model.num_layers} params={count_parameters(model):,} "
          f"device={device} epochs={args.epochs} lr={args.lr} select={args.select_metric}")

    config = {
        "task": "value (3-class) on cleaned self-play",
        "dirs": [str(d) for d in args.dirs], "index": str(args.index),
        "init_from": str(args.init_from) if args.init_from else None,
        "drop_fast": args.drop_fast,
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
        "weight_decay": args.weight_decay, "dropout": args.dropout,
        "num_layers": args.num_layers, "aug_copies": max(1, min(args.aug_copies, 4)),
        "augment": not args.no_augment, "patience": args.patience,
        "select_metric": args.select_metric, "seed": args.seed,
        "class_order": ["loss", "draw", "win"],
        "sample_weighted": True,
    }

    # ------------------------------------------------ 训练
    history = []
    best = {"score": float("inf"), "epoch": 0}
    bad = 0
    header = ("epoch | train_loss train_acc | val_loss  val_acc  brier  wbrier | "
              "recall(负/和/胜) | 领先P(胜) 9/10/11 | sec")
    print("\n" + header)
    print("-" * len(header))
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep = time.time()
        sum_loss = 0.0
        correct = tot = 0
        for xb, yb, wb in train_loader:
            xb, yb, wb = xb.to(device), yb.to(device), wb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = weighted_ce(logits, yb, wb)
            loss.backward()
            optimizer.step()
            sum_loss += loss.item() * yb.size(0)
            correct += (logits.argmax(1) == yb).sum().item()
            tot += yb.size(0)

        ev = evaluate(model, val_loader, device, calib, x_va, y_va)
        # 加权验证 brier：与训练目标一致的置信度指标
        proba = ev["proba"]
        v_pred = proba[:, VALUE_WIN] - proba[:, VALUE_LOSS]
        v_true = y_va.astype(np.float32) - 1.0
        w_va = w[va]
        wbrier = float((((v_pred - v_true) ** 2) * w_va).sum() / max(w_va.sum(), 1e-8))

        lead_txt = "/".join(
            f"{ev['lead'][k]['p_win']:.2f}" for k in ("9", "10", "11")
            if k in ev["lead"]) or "-"

        row = {
            "epoch": epoch,
            "train_loss": sum_loss / max(tot, 1), "train_acc": correct / max(tot, 1),
            "val_loss": ev["loss"], "val_acc": ev["acc"],
            "val_brier_v": ev["brier_v"], "val_wbrier": wbrier,
            "recall_loss": ev["recall"]["负"], "recall_draw": ev["recall"]["和"],
            "recall_win": ev["recall"]["胜"],
            "lead": ev["lead"], "val_pred_counts": ev["pred_counts"],
        }
        history.append(row)
        print(f"{epoch:5d} | {row['train_loss']:10.4f} {row['train_acc']:9.4f} | "
              f"{row['val_loss']:8.4f} {row['val_acc']:8.4f} {row['val_brier_v']:6.4f} "
              f"{wbrier:7.4f} | {row['recall_loss']:.3f}/{row['recall_draw']:.3f}/"
              f"{row['recall_win']:.3f} | {lead_txt:14s} | {time.time()-ep:5.1f}")

        state = {"model_state": model.state_dict(), "config": config, "epoch": epoch,
                 "num_layers": model.num_layers, "channels": list(model.channels),
                 "hidden": model.hidden, "num_classes": model.num_classes,
                 "class_order": ["loss", "draw", "win"], "class_names": list(CLASS_NAMES)}
        torch.save(state, args.out_dir / "last_value.pt")

        score = {"wbrier": wbrier, "brier": ev["brier_v"],
                 "acc": -ev["acc"], "loss": ev["loss"]}[args.select_metric]
        if score < best["score"] - 1e-6:
            best = {"score": score, "epoch": epoch, "row": row}
            bad = 0
            torch.save(state, args.out_dir / "best_value.pt")
        else:
            bad += 1
            if args.patience and bad >= args.patience:
                print(f"early stop at epoch {epoch} (best {best['epoch']})")
                break

    elapsed = time.time() - t0

    # ------------------------------------------------ 汇总
    best_row = best["row"]
    results = {
        "best_epoch": best["epoch"], "select_metric": args.select_metric,
        "val_loss": round(best_row["val_loss"], 6),
        "val_acc": round(best_row["val_acc"], 6),
        "val_brier_v": round(best_row["val_brier_v"], 6),
        "val_wbrier": round(best_row["val_wbrier"], 6),
        "recall": {"负": round(best_row["recall_loss"], 4),
                   "和": round(best_row["recall_draw"], 4),
                   "胜": round(best_row["recall_win"], 4)},
        "lead_p_win": best_row["lead"],
        "parameters": count_parameters(model),
        "train_positions": int(tr.sum()), "val_positions": int(va.sum()),
        "train_seconds": round(elapsed, 1),
    }

    if args.baseline is not None:
        print(f"\n=== 基线对比（同一验证集）: {args.baseline} ===")
        base = evaluate_baseline(args.baseline, x_va, y_va, calib, device)
        results["baseline"] = {"path": str(args.baseline),
                               **{k: (round(v, 6) if isinstance(v, float) else v)
                                  for k, v in base.items() if k != "lead"},
                               "lead_p_win": base["lead"]}
        print(f"{'':14s}{'brier':>9s}{'acc':>9s}   领先 P(胜) 9/10/11")
        print(f"{'baseline':14s}{base['brier_v']:9.4f}{base['acc']:9.4f}   "
              + "/".join(f"{base['lead'][k]['p_win']:.2f}" for k in ("9", "10", "11")
                         if k in base["lead"]))
        print(f"{'new':14s}{results['val_brier_v']:9.4f}{results['val_acc']:9.4f}   "
              + "/".join(f"{results['lead_p_win'][k]['p_win']:.2f}" for k in ("9", "10", "11")
                         if k in results["lead_p_win"]))

    calibration = {
        "best_epoch": best["epoch"], "total": best_row["lead"],
        "note": "p_win=价值网给黑方的胜率；actual=该组实际胜率；gap>0 表示偏乐观",
    }
    (args.out_dir / "calibration.json").write_text(
        json.dumps(json_safe(calibration), ensure_ascii=False, indent=2), encoding="utf-8")
    with open(args.out_dir / "history.csv", "w", encoding="utf-8") as fh:
        keys = ("epoch", "train_loss", "train_acc", "val_loss", "val_acc",
                "val_brier_v", "val_wbrier", "recall_loss", "recall_draw", "recall_win")
        fh.write(",".join(keys) + "\n")
        for r in history:
            fh.write(",".join(str(r[k]) for k in keys) + "\n")
    metrics = {"config": config, "best_epoch": best["epoch"], "results": results,
               "history": history}
    (args.out_dir / "metrics.json").write_text(
        json.dumps(json_safe(metrics), ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out_dir / "results.json").write_text(
        json.dumps(json_safe(results), ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n=== value net results (best epoch {best['epoch']}) ===")
    print(f"{'val_brier_v':>14}: {results['val_brier_v']:.6f}")
    print(f"{'val_acc':>14}: {results['val_acc']:.4f}")
    print(f"{'recall(负/和/胜)':>14}: {results['recall']}")
    print(f"{'lead P(win)':>14}: {results['lead_p_win']}")
    print(f"saved to: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

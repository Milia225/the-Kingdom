# cnn/train_value.py
"""训练价值网络（3 类：负 / 和 / 胜，行棋方视角）。

数据流
======
1. 读 SGF（主目录 + 若干补充目录，**递归**读取子文件夹）；
2. 按完整着法序列全局去重；
3. 按局划分训练 / 验证集（验证集只从主目录来，补充目录只进训练集）；
4. 逐局重放：每个局面 ``x = encode_board(board)``，并记录“该局面轮到谁走”；
5. 从 SGF 的 ``RE`` 解析黑方结果：``B...`` → +1，``W...`` → −1，``0`` → 0；
6. 转成**行棋方视角**的 z：轮到黑用原值，轮到白取反；
7. z ∈ {−1, 0, +1} 映射到类别 {0, 1, 2}，训练 5 层价值网络。

用法（在 the-Kingdom 目录下）::

    python cnn/train_value.py ^
        --qipu-dir D:\\PycharmProjects\\qipu\\qipu_merged ^
        --extra-dir D:\\PycharmProjects\\qipu\\gen_mm_300

``--extra-dir`` 是递归读取的，所以 ``gen_mm_300\\_draws`` 里的 88 局和棋
会自动进入训练集；不需要再单独指定子目录。

产物写入 ``cnn/runs/value/``：
    best_value.pt / last_value.pt / history.csv / metrics.json / results.json

几个约定
========
* **z 永远是行棋方视角**，不是黑方视角；白方被跳过（连续黑方走两手）时也一样。
* **和棋不能丢**：它是价值网络学会“只能和”的关键样本。
* ``RE[?]``（未完成）和 ``+T``（超时）的局会被跳过，不当作棋力标签。
* 低于 24 白子旧规则的棋谱会在重放时因非法手被自动跳过。
* 训练损失默认带类别权重（``--class-weight inv``）；验证损失不带权重，
  用于选模型和观察校准。类别权重会让 v 偏离真实先验，如果主要用于 MCTS，
  可以改成 ``--class-weight none`` 再对比。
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

from cnn.dataset import (
    GameRecord, default_qipu_dir, mirror_planes, replay_game, split_games,
)
from cnn.value_model import (
    KingdomValueNet, NUM_VALUE_CLASSES, VALUE_DRAW, VALUE_LOSS, VALUE_WIN,
    count_parameters,
)
from gotypes import Player
from sgf import SGFGame

#: 类别顺序与 cnn.value_model 保持一致：0=负，1=和，2=胜
CLASS_NAMES = ("负", "和", "胜")


# ---------------------------------------------------------------- 基础工具
def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def json_safe(value):
    """把 NaN 转成 None，避免写出非标准 JSON。"""
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def fmt_metric(value, width: int = 5) -> str:
    """格式化指标；缺失类别显示 n/a。"""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a".rjust(width)
    return f"{value:{width}.3f}"


def parse_result(text: str) -> int | None:
    """SGF 的 RE → 黑方结果：+1 黑胜，−1 白胜，0 和，None 不可用。

    兼容 ``B+11`` / ``B+100`` / ``W+Block`` / ``0`` / ``Draw``；
    ``?``（未完成）和 ``+T``（超时）不算棋力结果，返回 None。
    """
    s = (text or "").strip().upper()
    if not s or s == "?":
        return None
    if "+T" in s:                       # 超时判负，不作为价值标签
        return None
    if s.startswith("B"):
        return 1
    if s.startswith("W"):
        return -1
    if s in {"0", "DRAW", "D", "0.5"}:
        return 0
    return None


def game_key(game: SGFGame) -> tuple:
    """用完整着法序列作为一局棋的唯一指纹（跨目录去重用）。"""
    return tuple((player, move) for player, move, _ in game.moves)


def load_games_recursive(root: Path, seen: set) -> tuple[list[GameRecord], list, int, int]:
    """递归读取 ``root`` 下所有 ``*.sgf``，并做全局去重。

    返回 ``(games, skipped, duplicates, files)``：
      * ``seen`` 由调用方维护，跨目录共享，保证同一局只出现一次；
      * 解析失败 / 空棋谱不会被静默丢弃，会进入 ``skipped``。
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"棋谱目录不存在: {root}")

    games: list[GameRecord] = []
    skipped: list = []
    duplicates = 0
    files = sorted(root.rglob("*.sgf"))
    for path in files:
        try:
            text = path.read_text(encoding="utf-8")
            game = SGFGame.from_sgf(text)
        except Exception as exc:
            skipped.append((str(path), f"解析失败: {exc}"))
            continue
        if not game.moves:
            skipped.append((str(path), "空棋谱"))
            continue
        key = game_key(game)
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        games.append(GameRecord(path=path, moves=game.moves,
                                result=game.result))
    return games, skipped, duplicates, len(files)


def build_samples(games: list[GameRecord]):
    """把若干局棋谱变成 ``(X, class_labels, skipped)``。

    * X: ``(n, NUM_PLANES, 9, 5)`` float32（当前 NUM_PLANES=6）
    * class_labels: ``(n,)`` int64，取值 {0,1,2} 对应 {负,和,胜}
    """
    xs, cs = [], []
    skipped: list = []

    for game in games:
        black_z = parse_result(game.result)
        if black_z is None:
            skipped.append((game.path.name, f"无有效结果: {game.result!r}"))
            continue
        try:
            x, _y, _masks = replay_game(game)       # X 有用，y/mask 丢掉
        except ValueError as exc:
            skipped.append((game.path.name, str(exc)))
            continue
        if len(x) == 0:
            skipped.append((game.path.name, "无局面"))
            continue

        players = [p for p, _, _ in game.moves]
        if len(players) != len(x):
            skipped.append((game.path.name, "着法数与局面数不一致"))
            continue

        # 行棋方视角：黑方行棋用 black_z，白方行棋取反
        z = np.asarray([black_z if p is Player.black else -black_z
                        for p in players], dtype=np.int64)
        xs.append(x)
        cs.append(z + 1)                              # -1/0/+1 -> 0/1/2

    if not xs:
        raise RuntimeError("没有任何可用局面：请检查棋谱目录与 RE 结果")
    return np.concatenate(xs), np.concatenate(cs), skipped


def augment_value(x: np.ndarray, c: np.ndarray, copies: int):
    """棋盘对称增强：只变换局面，标签（胜负）不变。"""
    copies = max(1, min(int(copies), 4))
    if copies == 1:
        return x, c
    xs, cs = [x], [c]
    for k in range(1, copies):
        xs.append(mirror_planes(x, k))
        cs.append(c)
    return np.concatenate(xs), np.concatenate(cs)


class ValueDataset(Dataset):
    """``(局面, 类别)`` 数据集。"""

    def __init__(self, x: np.ndarray, c: np.ndarray):
        self.x = torch.from_numpy(np.ascontiguousarray(x))
        self.c = torch.from_numpy(np.ascontiguousarray(c))

    def __len__(self) -> int:
        return len(self.c)

    def __getitem__(self, index: int):
        return self.x[index], self.c[index]


# ---------------------------------------------------------------- 训练 / 评估
def class_counts(labels: np.ndarray) -> np.ndarray:
    return np.bincount(labels, minlength=NUM_VALUE_CLASSES).astype(np.int64)


def make_class_weights(labels: np.ndarray, mode: str):
    """返回 ``(weight_tensor or None, counts)``。"""
    counts = class_counts(labels)
    if mode == "none":
        return None, counts
    weights = counts.sum() / (NUM_VALUE_CLASSES * np.maximum(counts, 1.0))
    weights = weights / weights.mean()                 # 均值归一，稳定学习率
    return torch.tensor(weights, dtype=torch.float32), counts


def train_one_epoch(model, loader, optimizer, device, class_weight):
    model.train()
    total_loss = 0.0
    correct = total = 0
    for x, c in loader:
        x = x.to(device, non_blocking=True)
        c = c.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits, c, weight=class_weight)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * c.size(0)
        correct += (logits.argmax(1) == c).sum().item()
        total += c.size(0)
    return {"loss": total_loss / max(total, 1),
            "acc": correct / max(total, 1)}


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    """无权重交叉熵 + 准确率 + Brier(v) + 三类召回。"""
    model.eval()
    total_loss = 0.0
    correct = total = 0
    brier_sum = 0.0
    per_correct = np.zeros(NUM_VALUE_CLASSES, dtype=np.int64)
    per_total = np.zeros(NUM_VALUE_CLASSES, dtype=np.int64)
    pred_counts = np.zeros(NUM_VALUE_CLASSES, dtype=np.int64)

    for x, c in loader:
        x = x.to(device, non_blocking=True)
        c = c.to(device, non_blocking=True)
        logits = model(x)
        loss = F.cross_entropy(logits, c)              # 不带类别权重
        total_loss += loss.item() * c.size(0)

        pred = logits.argmax(1)
        correct += (pred == c).sum().item()

        proba = F.softmax(logits, dim=1)
        v_pred = proba[:, VALUE_WIN] - proba[:, VALUE_LOSS]
        v_true = c.float() - 1.0                       # 0/1/2 -> -1/0/+1
        brier_sum += ((v_pred - v_true) ** 2).sum().item()

        cn = c.detach().cpu().numpy()
        pn = pred.detach().cpu().numpy()
        for k in range(NUM_VALUE_CLASSES):
            per_total[k] += int((cn == k).sum())
            per_correct[k] += int(((cn == k) & (pn == k)).sum())
        pred_counts += np.bincount(pn, minlength=NUM_VALUE_CLASSES)
        total += c.size(0)

    recall = {}
    for k, name in enumerate(CLASS_NAMES):
        recall[name] = (per_correct[k] / per_total[k]) if per_total[k] else float("nan")

    return {
        "loss": total_loss / max(total, 1),
        "acc": correct / max(total, 1),
        "brier_v": brier_sum / max(total, 1),
        "recall": recall,
        "label_counts": per_total.tolist(),
        "pred_counts": pred_counts.tolist(),
    }


# ---------------------------------------------------------------- 主流程
def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="国王与大臣棋：价值网络训练（3 类：负/和/胜）")
    parser.add_argument("--qipu-dir", type=Path, default=None,
                        help="主棋谱目录；验证集只从这里按局划分")
    parser.add_argument("--extra-dir", type=Path, action="append", default=[],
                        help="补充棋谱目录，可多次指定；递归读取，只进训练集")
    parser.add_argument("--out-dir", type=Path,
                        default=ROOT / "cnn" / "runs" / "value")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--num-layers", type=int, default=5)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--aug-copies", type=int, default=4)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--class-weight", choices=("none", "inv"), default="inv",
                        help="inv=按类别频率取倒数并归一化；none=不加权")
    parser.add_argument("--patience", type=int, default=8,
                        help="验证集无提升多少轮后早停；0 表示不早停")
    parser.add_argument("--select-metric", choices=("brier", "acc", "loss"),
                        default="brier",
                        help="选模指标：brier/acc/loss（统一按越低越好，acc 取负）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-games", type=int, default=0,
                        help="调试用：只取 N 局（会打乱“验证集只来自主目录”的规则）")
    args = parser.parse_args(argv)

    if args.epochs < 1:
        parser.error("--epochs 至少为 1")
    if args.num_layers < 1:
        parser.error("--num-layers 至少为 1")
    if not 0.0 < args.val_ratio < 1.0:
        parser.error("--val-ratio 必须在 (0, 1) 之间")
    if args.max_games and args.max_games < 2:
        parser.error("--max-games 至少为 2")

    set_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------ 读棋谱
    qipu_dir = args.qipu_dir if args.qipu_dir is not None else default_qipu_dir()
    qipu_dir = Path(qipu_dir)
    print(f"主棋谱目录: {qipu_dir}")

    seen: set = set()
    main_games, main_skipped, main_dup, main_files = load_games_recursive(
        qipu_dir, seen)

    extra_games: list = []
    extra_skipped: list = []
    extra_dup = 0
    extra_files = 0
    for directory in args.extra_dir:
        games, skipped, dup, files = load_games_recursive(directory, seen)
        extra_games.extend(games)
        extra_skipped.extend(skipped)
        extra_dup += dup
        extra_files += files
        print(f"补充棋谱目录: {directory}  files={files} games={len(games)} "
              f"dup={dup} skipped={len(skipped)}")

    if not main_games:
        raise RuntimeError(f"主目录没有可用棋谱: {qipu_dir}")

    # ------------------------------------------------ 训练 / 验证划分
    if args.max_games > 0:
        all_games = main_games + extra_games
        rng = np.random.default_rng(args.seed)
        picked = rng.permutation(len(all_games))[:args.max_games]
        all_games = [all_games[i] for i in picked]
        train_games, val_games = split_games(
            all_games, args.val_ratio, args.seed)
        print(f"[调试] --max-games={args.max_games}，验证集来源规则被打乱")
    else:
        train_main, val_games = split_games(
            main_games, args.val_ratio, args.seed)
        train_games = train_main + extra_games

    if not train_games or not val_games:
        raise RuntimeError("训练集或验证集为空")

    # ------------------------------------------------ 构造样本
    x_tr, c_tr, bad_tr = build_samples(train_games)
    x_va, c_va, bad_va = build_samples(val_games)
    train_positions = int(len(c_tr))
    val_positions = int(len(c_va))

    if not args.no_augment and args.aug_copies > 1:
        x_tr, c_tr = augment_value(x_tr, c_tr, args.aug_copies)

    class_weight, counts_train = make_class_weights(c_tr, args.class_weight)
    if class_weight is not None:
        class_weight = class_weight.to(device)

    train_ds = ValueDataset(x_tr, c_tr)
    val_ds = ValueDataset(x_va, c_va)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, drop_last=False, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, num_workers=0)

    counts_val = class_counts(c_va)
    print("\n=== dataset ===")
    print(f"main : files={main_files} games={len(main_games)} "
          f"dup={main_dup} skipped={len(main_skipped)}")
    print(f"extra: files={extra_files} games={len(extra_games)} "
          f"dup={extra_dup} skipped={len(extra_skipped)}")
    print(f"train games={len(train_games)}  val games={len(val_games)}")
    print(f"train positions={train_positions} -> augmented={len(c_tr)}  "
          f"val positions={val_positions}")
    print("train class counts: " + "  ".join(
        f"{name}={int(counts_train[k])}" for k, name in enumerate(CLASS_NAMES)))
    print("val   class counts: " + "  ".join(
        f"{name}={int(counts_val[k])}" for k, name in enumerate(CLASS_NAMES)))
    if class_weight is not None:
        print("class weights: " + "  ".join(
            f"{name}={float(w):.4f}" for name, w in zip(CLASS_NAMES, class_weight)))
    if main_skipped or extra_skipped or bad_tr or bad_va:
        print(f"skipped (first 5): "
              f"{(main_skipped + extra_skipped + bad_tr + bad_va)[:5]}")

    # ------------------------------------------------ 模型 / 优化器
    model = KingdomValueNet(num_layers=args.num_layers,
                            dropout=args.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)
    num_params = count_parameters(model)
    print(f"\nvalue net: layers={model.num_layers} channels={model.channels} "
          f"hidden={model.hidden} parameters={num_params:,}")
    print(f"device={device} epochs={args.epochs} batch={args.batch_size} "
          f"lr={args.lr} dropout={args.dropout} "
          f"class_weight={args.class_weight} select={args.select_metric}")

    config = {
        "task": "value (3-class: loss/draw/win, side-to-move perspective)",
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
        "weight_decay": args.weight_decay, "dropout": args.dropout,
        "num_layers": args.num_layers, "val_ratio": args.val_ratio,
        "aug_copies": max(1, min(args.aug_copies, 4)),
        "augment": not args.no_augment,
        "class_weight": args.class_weight, "seed": args.seed,
        "select_metric": args.select_metric,
        "device": str(device), "qipu_dir": str(qipu_dir),
        "extra_dirs": [str(d) for d in args.extra_dir],
        "class_order": ["loss", "draw", "win"],
    }

    # ------------------------------------------------ 训练循环
    history: list[dict] = []
    best_score = float("inf")
    best_epoch = 0
    bad_epochs = 0
    t0 = time.time()
    header = ("epoch | train_loss  train_acc | val_loss  val_acc  brier_v | "
              "recall(负/和/胜) | sec")
    print("\n" + header)
    print("-" * len(header))

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        tr = train_one_epoch(model, train_loader, optimizer, device,
                             class_weight)
        va = evaluate(model, val_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": tr["loss"], "train_acc": tr["acc"],
            "val_loss": va["loss"], "val_acc": va["acc"],
            "val_brier_v": va["brier_v"],
            "recall_loss": va["recall"]["负"],
            "recall_draw": va["recall"]["和"],
            "recall_win": va["recall"]["胜"],
            "val_label_counts": va["label_counts"],
            "val_pred_counts": va["pred_counts"],
        }
        history.append(row)
        print(f"{epoch:5d} | {tr['loss']:10.4f} {tr['acc']:10.4f} | "
              f"{va['loss']:8.4f} {va['acc']:8.4f} {va['brier_v']:8.4f} | "
              f"{fmt_metric(va['recall']['负'])}/"
              f"{fmt_metric(va['recall']['和'])}/"
              f"{fmt_metric(va['recall']['胜'])} | {time.time() - ep_t0:5.1f}")

        state = {
            "model_state": model.state_dict(),
            "config": config,
            "epoch": epoch,
            "num_layers": model.num_layers,
            "channels": list(model.channels),
            "hidden": model.hidden,
            "num_classes": model.num_classes,
            "class_order": ["loss", "draw", "win"],
            "class_names": list(CLASS_NAMES),
        }
        torch.save(state, args.out_dir / "last_value.pt")

        if args.select_metric == "brier":
            score = va["brier_v"]
        elif args.select_metric == "acc":
            score = -va["acc"]
        else:
            score = va["loss"]
        if score < best_score - 1e-6:
            best_score = score
            best_epoch = epoch
            bad_epochs = 0
            torch.save(state, args.out_dir / "best_value.pt")
        else:
            bad_epochs += 1
            if args.patience > 0 and bad_epochs >= args.patience:
                print(f"early stop at epoch {epoch} (best epoch {best_epoch})")
                break

    elapsed = time.time() - t0

    # ------------------------------------------------ 用 best 权重汇总
    best_path = args.out_dir / "best_value.pt"
    checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    final = evaluate(model, val_loader, device)
    final.update({
        "best_epoch": best_epoch,
        "select_metric": args.select_metric,
        "parameters": num_params,
        "train_positions": train_positions,
        "val_positions": val_positions,
        "train_seconds": round(elapsed, 2),
    })

    keys = ("epoch", "train_loss", "train_acc", "val_loss", "val_acc",
            "val_brier_v", "recall_loss", "recall_draw", "recall_win")
    with open(args.out_dir / "history.csv", "w", encoding="utf-8") as fh:
        fh.write(",".join(keys) + "\n")
        for row in history:
            cells = []
            for k in keys:
                v = row[k]
                if isinstance(v, float) and math.isnan(v):
                    cells.append("")
                else:
                    cells.append(str(v))
            fh.write(",".join(cells) + "\n")

    metrics = {
        "config": config,
        "dataset": {
            "main_files": main_files, "main_games": len(main_games),
            "main_duplicates": main_dup, "main_skipped": len(main_skipped),
            "extra_files": extra_files, "extra_games": len(extra_games),
            "extra_duplicates": extra_dup, "extra_skipped": len(extra_skipped),
            "train_games": len(train_games), "val_games": len(val_games),
            "train_positions": train_positions,
            "train_positions_augmented": int(len(c_tr)),
            "val_positions": val_positions,
            "train_class_counts": counts_train.tolist(),
            "val_class_counts": counts_val.tolist(),
            "class_weights": (None if class_weight is None
                              else [float(w) for w in class_weight.cpu()]),
        },
        "best_epoch": best_epoch,
        "select_metric": args.select_metric,
        "best_score": best_score,
        "results": final,
        "history": history,
    }
    with open(args.out_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(json_safe(metrics), fh, ensure_ascii=False, indent=2)
    with open(args.out_dir / "results.json", "w", encoding="utf-8") as fh:
        json.dump(json_safe(final), fh, ensure_ascii=False, indent=2)

    print("\n=== value net results (best epoch) ===")
    print(f"{'best_epoch':>14}: {best_epoch}")
    print(f"{'select_metric':>14}: {args.select_metric}")
    print(f"{'val_loss':>14}: {final['loss']:.6f}")
    print(f"{'val_acc':>14}: {final['acc']:.4f}")
    print(f"{'val_brier_v':>14}: {final['brier_v']:.6f}")
    for name in CLASS_NAMES:
        print(f"{'recall_' + name:>14}: {fmt_metric(final['recall'][name], 6)}")
    print(f"{'val_pred':>14}: " + "  ".join(
        f"{name}={n}" for name, n in zip(CLASS_NAMES, final["pred_counts"])))
    print(f"saved to: {args.out_dir}")


if __name__ == "__main__":
    main()

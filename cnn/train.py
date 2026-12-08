# cnn/train.py
"""训练三层卷积动作决策模型（方法三：掩码训练）。

网络结构保持 1406 维输出不变；计算交叉熵前把非法动作 logits 置为 -inf，
使 softmax / 梯度只作用在合法动作上。

数据目录与验证集划分：
  * 数据目录优先级：``--qipu-dir`` > 环境变量 ``KINGDOM_QIPU_DIR`` > 仓库内 ``cleanqipu/``；
  * 验证集：默认按 ``--val-ratio``（默认 0.2）**按局随机划分**；
    想复现旧行为可显式传 ``--val-files 006.sgf 021.sgf ...``。
  不再内置任何写死的棋谱文件名。

用法（在 the-Kingdom-main 目录下）::

    python cnn/train.py                              # 12 epoch / batch 64 / lr 1e-3
    python cnn/train.py --epochs 5                   # 快速试跑

产物写入 ``cnn/runs/masked/``：
    best_model.pt / last_model.pt / history.csv / metrics.json / loss_curve.png
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cnn.dataset import (
    FIXED_VAL_FILES, DatasetStats, default_qipu_dir, load_dataset,
)
from cnn.model import KingdomCNN, count_parameters


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def masked_cross_entropy(logits: torch.Tensor, target: torch.Tensor,
                         mask: torch.Tensor,
                         label_smoothing: float = 0.0) -> torch.Tensor:
    """掩码交叉熵：非法动作置 -inf，损失与梯度只流经合法动作。

    ``label_smoothing`` 也只在合法动作之间做平滑，避免 -inf 类被计入。
    """
    masked_logits = logits.masked_fill(~mask, float("-inf"))
    log_probs = F.log_softmax(masked_logits, dim=1)
    nll = -log_probs.gather(1, target.unsqueeze(1)).squeeze(1)
    if label_smoothing > 0:
        smooth = (-log_probs.masked_fill(~mask, 0.0).sum(dim=1)
                  / mask.sum(dim=1).clamp(min=1))
        nll = (1.0 - label_smoothing) * nll + label_smoothing * smooth
    return nll.mean()


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, label_smoothing: float,
             device: torch.device) -> dict:
    """返回掩码损失 / masked top1 / masked top5，并保留未掩码指标作参考。"""
    model.eval()
    total_loss = total_loss_raw = 0.0
    correct = top5 = masked_correct = masked_top5 = total = 0
    for x, y, mask in loader:
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        logits = model(x)
        total_loss += masked_cross_entropy(
            logits, y, mask, label_smoothing).item() * y.size(0)
        total_loss_raw += F.cross_entropy(
            logits, y, label_smoothing=label_smoothing).item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        top5 += logits.topk(min(5, logits.size(1)), dim=1).indices \
            .eq(y.view(-1, 1)).any(dim=1).sum().item()
        masked_logits = logits.masked_fill(~mask, float("-inf"))
        masked_correct += (masked_logits.argmax(1) == y).sum().item()
        masked_top5 += masked_logits.topk(5, dim=1).indices \
            .eq(y.view(-1, 1)).any(dim=1).sum().item()
        total += y.size(0)
    return {
        "loss": total_loss / max(total, 1),
        "loss_unmasked": total_loss_raw / max(total, 1),
        "top1": correct / max(total, 1),
        "top5": top5 / max(total, 1),
        "masked_top1": masked_correct / max(total, 1),
        "masked_top5": masked_top5 / max(total, 1),
    }


def train_one_epoch(model, loader, label_smoothing: float,
                    optimizer, device) -> dict:
    model.train()
    total_loss = correct = total = 0
    for x, y, mask in loader:
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = masked_cross_entropy(logits, y, mask, label_smoothing)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)
    return {"loss": total_loss / max(total, 1),
            "top1": correct / max(total, 1)}


@torch.no_grad()
def measure_inference_time(model: nn.Module, loader: DataLoader,
                           device: torch.device, repeats: int = 5) -> float:
    """返回单局面（batch=1）前向推理平均耗时，单位毫秒。"""
    model.eval()
    samples = []
    for x, _y, _m in loader:
        samples.append(x[0:1])
        if len(samples) >= 32:
            break
    if not samples:
        return float("nan")
    for _ in range(3):                       # warmup
        for s in samples:
            model(s.to(device))
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeats):
        for s in samples:
            model(s.to(device))
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / (len(samples) * repeats) * 1000.0


def plot_history(history: list[dict], path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="train")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="val")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss")
    axes[0].set_title("Cross-entropy loss"); axes[0].legend()
    axes[1].plot(epochs, [h["train_top1"] for h in history], label="train top1")
    axes[1].plot(epochs, [h["val_top1"] for h in history], label="val top1")
    axes[1].plot(epochs, [h["val_masked_top1"] for h in history],
                 label="val masked top1")
    axes[1].plot(epochs, [h["val_masked_top5"] for h in history],
                 label="val masked top5")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("accuracy")
    axes[1].set_title("Accuracy"); axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Kingdom CNN 掩码训练脚本")
    parser.add_argument("--qipu-dir", type=Path, default=None,
                        help="棋谱目录；不传则用环境变量 KINGDOM_QIPU_DIR（不会回退到仓库内 cleanqipu）")
    parser.add_argument("--extra-dir", type=Path, action="append", default=[],
                        help="补充棋谱目录，可多次指定；只加入训练集")
    parser.add_argument("--out-dir", type=Path,
                        default=ROOT / "cnn" / "runs" / "masked")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--val-ratio", type=float, default=0.2,
                        help="仅在 --val-files 为空时生效")
    parser.add_argument("--val-files", type=str, nargs="*",
                        default=[],
                        help="固定验证棋谱文件名（可指定多份）；留空则按 --val-ratio 随机划分")
    parser.add_argument("--no-augment", action="store_true",
                        help="关闭棋盘对称性数据增强")
    parser.add_argument("--aug-copies", type=int, default=4,
                        help="增强倍数（1~4，默认 4）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init-from", type=Path, default=None,
                        help="从已有权重继续训练（微调），而不是随机初始化")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    if args.epochs < 2:
        parser.error("作业要求至少训练 2 个 epoch")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    # ------------------------------------------------ 数据
    # 目录解析放在参数解析之后：这样 --qipu-dir 能真正覆盖环境变量，
    # 且两者都没给时会立刻报错（不会静默去读仓库里的旧数据）。
    if args.qipu_dir is None:
        args.qipu_dir = default_qipu_dir()
    print(f"棋谱目录: {args.qipu_dir}")

    train_ds, val_ds, stats = load_dataset(
        args.qipu_dir, args.val_ratio, args.seed,
        augment=not args.no_augment, copies=args.aug_copies,
        extra_dirs=tuple(args.extra_dir), val_files=tuple(args.val_files))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False)

    # 硬性校验：目标动作必须在合法掩码内，否则掩码交叉熵无定义
    for ds in (train_ds, val_ds):
        idx = torch.arange(len(ds))
        assert bool(ds.masks[idx, ds.y].all()), "样本目标动作不在合法掩码内"
    if args.val_files:
        assert set(stats.val_files) == set(args.val_files), "固定验证集不匹配"

    print("=== dataset ===")
    for key, value in stats.as_dict().items():
        print(f"{key:>14}: {value}")
    print("duplicates:", stats.duplicates)
    print("val files (fixed, never in train):", stats.val_files)
    print("train files:", sorted(stats.train_files))

    # ------------------------------------------------ 模型 / 优化器
    model = KingdomCNN().to(device)
    if args.init_from is not None:
        checkpoint = torch.load(args.init_from, map_location="cpu",
                                weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        print(f"initialized from: {args.init_from} "
              f"(epoch {checkpoint.get('epoch', '?')})")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)
    num_params = count_parameters(model)
    print(f"parameters: {num_params:,}")
    print(f"device: {device}, epochs: {args.epochs}, batch: {args.batch_size}, "
          f"lr: {args.lr}, loss: masked CE (ls={args.label_smoothing})")

    random_top1 = 1.0 / stats.mean_legal if stats.mean_legal else float("nan")
    print(f"random baseline (uniform over legal moves): {random_top1:.3%}")

    config = {
        "method": "masked training (1406 classes, illegal logits = -inf)",
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing, "seed": args.seed,
        "val_ratio": args.val_ratio, "val_files": list(args.val_files),
        "device": str(device),
        "augment": not args.no_augment, "aug_copies": stats.augment_copies,
        "extra_dirs": [str(p) for p in args.extra_dir],
        "init_from": str(args.init_from) if args.init_from else None,
        "dataset": stats.as_dict(),
        "duplicates": stats.duplicates,
    }

    # ------------------------------------------------ 训练
    history: list[dict] = []
    best_masked = -1.0
    best_epoch = 0
    t0 = time.time()
    header = ("epoch | train_loss  train_top1 | val_loss  val_top1  "
              "val_top5  masked_top1  masked_top5 | sec")
    print("\n" + header)
    print("-" * len(header))
    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        tr = train_one_epoch(model, train_loader, args.label_smoothing,
                             optimizer, device)
        va = evaluate(model, val_loader, args.label_smoothing, device)
        row = {"epoch": epoch,
               "train_loss": tr["loss"], "train_top1": tr["top1"],
               "val_loss": va["loss"], "val_loss_unmasked": va["loss_unmasked"],
               "val_top1": va["top1"], "val_top5": va["top5"],
               "val_masked_top1": va["masked_top1"],
               "val_masked_top5": va["masked_top5"]}
        history.append(row)
        print(f"{epoch:5d} | {tr['loss']:10.4f} {tr['top1']:11.4f} | "
              f"{va['loss']:8.4f} {va['top1']:9.4f} {va['top5']:9.4f} "
              f"{va['masked_top1']:11.4f} {va['masked_top5']:12.4f} | "
              f"{time.time() - ep_t0:5.1f}")

        state = {"model_state": model.state_dict(),
                 "config": config, "epoch": epoch}
        torch.save(state, args.out_dir / "last_model.pt")
        if va["masked_top1"] > best_masked:
            best_masked = va["masked_top1"]
            best_epoch = epoch
            torch.save(state, args.out_dir / "best_model.pt")

    elapsed = time.time() - t0

    # ------------------------------------------------ 指标汇总
    best_ckpt = torch.load(args.out_dir / "best_model.pt", map_location=device,
                           weights_only=False)
    model.load_state_dict(best_ckpt["model_state"])
    infer_ms = measure_inference_time(model, val_loader, device)
    best_row = history[best_epoch - 1]
    results = {
        "masked_top1": round(best_row["val_masked_top1"], 6),
        "masked_top5": round(best_row["val_masked_top5"], 6),
        "val_loss": round(best_row["val_loss"], 6),
        "val_loss_unmasked": round(best_row["val_loss_unmasked"], 6),
        "parameters": num_params,
        "inference_ms_per_step": round(infer_ms, 4),
        "training_sec": round(elapsed, 2),
    }

    csv_keys = ("epoch", "train_loss", "train_top1", "val_loss",
                "val_loss_unmasked", "val_top1", "val_top5",
                "val_masked_top1", "val_masked_top5")
    with open(args.out_dir / "history.csv", "w", encoding="utf-8") as fh:
        fh.write(",".join(csv_keys) + "\n")
        for row in history:
            fh.write(",".join(str(row[k]) for k in csv_keys) + "\n")

    metrics = {"config": config, "best_epoch": best_epoch,
               "results": results, "random_top1": random_top1,
               "last": history[-1], "history": history}
    with open(args.out_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=2)
    with open(args.out_dir / "results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    plot_history(history, args.out_dir / "loss_curve.png")

    print("\n=== 方法三：掩码训练 · 结果（best epoch）===")
    for key, value in results.items():
        print(f"{key:>24}: {value}")
    print(f"{'best_epoch':>24}: {best_epoch}")
    print(f"saved to: {args.out_dir}")


if __name__ == "__main__":
    main()

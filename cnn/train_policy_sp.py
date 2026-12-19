# cnn/train_policy_sp.py
"""用**自对弈的 π** 训练策略网络（软标签 + 掩码交叉熵）。

这是强化学习真正发生的那一步
============================
以前训策略网用的是棋谱里的「落子」（硬标签），于是它学到的是"照抄那一手"——
包括温度采样出来的次优手、随机开局那几手。本脚本的目标是 MCTS 的**访问分布 π**：

    loss = -Σ  π(a) · log softmax(logits)(a)      （只在合法走法上归一化）

网络学的不再是"走哪一手"，而是"每一手各有多大把握"。

数据划分（按批次，不按比例切）
==============================
    --dirs      r1（402 局 / 22402 样本）  训练
    --val-dirs  r2（100 局 / 5007 样本）   验证   ← 模型从没见过的一批

默认 ``--drop-fast 1``：丢掉随机开局那几手（visits == 0），它们的 π 是 one-hot 假标签。

验收指标（全部离线，秒级，不需要下棋）
======================================
    一致率   模型首选 == π 里访问最多的那一手
    π质量    模型给"老师首选"分配的概率
    CE       -Σ π·log p（就是训练目标本身）
    分层      按手数 1-15 / 16-30 / 31-50 / 51+

产物（默认 cnn/runs/policy_r3/）
================================
    best_model.pt / last_model.pt / history.csv / metrics.json / results.json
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

from cnn.dataset import _AUG_LUT, mirror_planes
from cnn.model import KingdomCNN, count_parameters
from self_play import load_games

#: π 稠密化后的列数（实测每手最多 40 项，中位 17）
PI_COLS = 48
BUCKETS = ((0, 15, "1-15"), (15, 30, "16-30"), (30, 50, "31-50"), (50, 10 ** 9, "51+"))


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


# ---------------------------------------------------------------- 数据
def load_split(dirs, drop_fast: int, tag: str) -> dict:
    """读一个或多个 out-dir，拼成 (planes, mask, π_topk_idx/val, ply, game)。"""
    xs, ms, pls, gs = [], [], [], []
    idx_cols, val_cols = [], []
    for ki, d in enumerate(dirs):
        # 策略训练只用新规则下采的 6 平面样本；旧 7 平面样本的 π 来自旧规则/旧价值，拒绝使用
        p = load_games(Path(d), drop_unfinished=True, drop_fast=drop_fast,
                       allow_legacy_planes=False)
        n = len(p["z"])
        if n == 0:
            print(f"[skip] {d} 没有可用样本")
            continue
        ptr = p["pi_ptr"]
        cnt = np.diff(ptr)
        idx = np.zeros((n, PI_COLS), dtype=np.int64)
        val = np.zeros((n, PI_COLS), dtype=np.float32)
        bad = 0
        for i in range(n):
            s, e = int(ptr[i]), int(ptr[i + 1])
            m = min(e - s, PI_COLS)
            if m <= 0:
                bad += 1
                continue
            idx[i, :m] = p["pi_idx"][s:s + m]
            v = p["pi_val"][s:s + m].astype(np.float32)
            tot = float(v.sum())
            val[i, :m] = v / tot if tot > 0 else 1.0 / m
        # π 的下标必须落在合法掩码内，否则 log_softmax 会取到 -inf
        nz = val > 0
        owner = np.repeat(np.arange(n), nz.sum(axis=1))
        legal = p["mask"][owner, idx[nz]]
        if not bool(legal.all()):
            raise RuntimeError(f"{d}: 有 {int((~legal).sum())} 个 π 下标不在合法掩码内")

        xs.append(p["planes"])
        ms.append(p["mask"])
        pls.append(p["ply"].astype(np.int32))
        gs.append(p["game"].astype(np.int64) + ki * 10 ** 6)
        idx_cols.append(idx)
        val_cols.append(val)
        print(f"[load {tag}] {d}: {n} 个样本（π 非零项中位 "
              f"{int(np.median(cnt)) if n else 0}，截断/丢弃 {bad}）")

    if not xs:
        raise RuntimeError(f"{tag} 没有可用数据")
    return {
        "planes": np.concatenate(xs), "mask": np.concatenate(ms),
        "idx": np.concatenate(idx_cols), "val": np.concatenate(val_cols),
        "ply": np.concatenate(pls), "game": np.concatenate(gs),
    }


def augment_pi(data: dict, copies: int) -> dict:
    """镜像增强：局面做对称变换，π 的下标同步换位（值不变）。"""
    copies = max(1, min(int(copies), 4))
    if copies == 1:
        return data
    out = {k: [v] for k, v in data.items()}
    for k in range(1, copies):
        lut = _AUG_LUT[k]
        out["planes"].append(mirror_planes(data["planes"], k))
        out["mask"].append(data["mask"][:, lut])
        out["idx"].append(lut[data["idx"]])          # 动作下标按对称性换位
        out["val"].append(data["val"])
        out["ply"].append(data["ply"])
        out["game"].append(data["game"])
    return {k: np.concatenate(v) for k, v in out.items()}


def game_weights(game: np.ndarray, cap: int) -> np.ndarray:
    """按局封顶：w = min(1, cap / 该局样本数)，避免长和棋局刷样本量。"""
    if cap <= 0:
        return np.ones(len(game), dtype=np.float32)
    ug, inv = np.unique(game, return_inverse=True)
    counts = np.bincount(inv)
    return np.minimum(1.0, float(cap) / counts[inv]).astype(np.float32)


class PolicyDataset(Dataset):
    def __init__(self, data: dict, w: np.ndarray):
        self.x = torch.from_numpy(np.ascontiguousarray(data["planes"]))
        self.mask = torch.from_numpy(np.ascontiguousarray(data["mask"]))
        self.idx = torch.from_numpy(np.ascontiguousarray(data["idx"]))
        self.val = torch.from_numpy(np.ascontiguousarray(data["val"]))
        self.w = torch.from_numpy(np.ascontiguousarray(w))

    def __len__(self) -> int:
        return len(self.w)

    def __getitem__(self, i: int):
        return self.x[i], self.mask[i], self.idx[i], self.val[i], self.w[i]


# ---------------------------------------------------------------- 损失 / 指标
def masked_soft_ce(logits: torch.Tensor, mask: torch.Tensor, idx: torch.Tensor,
                   val: torch.Tensor, w: torch.Tensor | None = None) -> torch.Tensor:
    """掩码软标签交叉熵：非法动作 -inf，损失只累加 π 有质量的位置。

    填充位（val == 0）必须排除：``0 * (-inf) = nan``。
    """
    masked = logits.masked_fill(~mask, float("-inf"))
    logp = torch.log_softmax(masked, dim=1)
    sel = logp.gather(1, idx)
    term = torch.where(val > 0, val * sel, torch.zeros_like(sel))
    per = -term.sum(dim=1)
    if w is None:
        return per.mean()
    return (per * w).sum() / w.sum().clamp(min=1e-8)


@torch.no_grad()
def evaluate(model, loader, device, ply: np.ndarray) -> dict:
    model.eval()
    n = len(loader.dataset)
    agree = np.zeros(n, dtype=bool)
    mass = np.zeros(n, dtype=np.float32)
    ce = np.zeros(n, dtype=np.float32)
    off = 0
    for x, mask, idx, val, _w in loader:
        x, mask = x.to(device), mask.to(device)
        idx_d, val_d = idx.to(device), val.to(device)
        logits = model(x)
        masked = logits.masked_fill(~mask, float("-inf"))
        logp = torch.log_softmax(masked, dim=1)
        top = masked.argmax(dim=1)
        pi_top = idx_d.gather(1, val_d.argmax(dim=1).unsqueeze(1)).squeeze(1)
        agree[off:off + len(x)] = (top == pi_top).cpu().numpy()
        mass[off:off + len(x)] = logp.gather(
            1, pi_top.unsqueeze(1)).exp().squeeze(1).cpu().numpy()
        sel = logp.gather(1, idx_d)
        term = torch.where(val_d > 0, val_d * sel, torch.zeros_like(sel))
        ce[off:off + len(x)] = (-term.sum(dim=1)).cpu().numpy()
        off += len(x)

    by_ply = {}
    for lo, hi, name in BUCKETS:
        s = (ply >= lo) & (ply < hi)
        if s.sum() == 0:
            continue
        by_ply[name] = {"n": int(s.sum()), "agree": round(float(agree[s].mean()), 4),
                        "mass": round(float(mass[s].mean()), 4),
                        "ce": round(float(ce[s].mean()), 4)}
    return {
        "agree": float(agree.mean()), "mass": float(mass.mean()), "ce": float(ce.mean()),
        "by_ply": by_ply,
    }


@torch.no_grad()
def evaluate_baseline(path: Path, data: dict, device, ply: np.ndarray,
                      batch: int = 256) -> dict:
    """在同一份验证数据上评一个旧策略网，用来判断这轮 π 训练到底有没有用。"""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    conv = sorted((k for k in state if k.startswith("convs.") and k.endswith(".weight")),
                  key=lambda s: int(s.split(".")[1]))
    net = KingdomCNN(in_planes=int(state[conv[0]].shape[1]),
                     num_actions=int(state["fc2.weight"].shape[0]),
                     channels=tuple(int(state[k].shape[0]) for k in conv),
                     hidden=int(state["fc1.weight"].shape[0]))
    net.load_state_dict(state)
    net.to(device).eval()

    ds = PolicyDataset(data, np.ones(len(data["ply"]), dtype=np.float32))
    loader = DataLoader(ds, batch_size=batch, shuffle=False)
    return evaluate(net, loader, device, ply)


# ---------------------------------------------------------------- 主流程
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="用自对弈 π 训练策略网（软标签交叉熵）")
    ap.add_argument("--dirs", nargs="+", required=True, help="训练数据（如 r1_a r1_b r1_c）")
    ap.add_argument("--val-dirs", nargs="+", default=None,
                    help="验证数据（模型没见过的一批）；不给则用 --val-ratio 按局从 --dirs 里切")
    ap.add_argument("--val-ratio", type=float, default=0.15,
                    help="未给 --val-dirs 时，按局切出多少做验证（默认 0.15）")
    ap.add_argument("--drop-fast", type=int, default=1,
                    help="丢掉 visits < N 的手；策略训练默认 1（随机开局那几手）")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "cnn" / "runs" / "policy_r3")
    ap.add_argument("--init-from", type=Path, default=ROOT / "cnn" / "runs" / "policy_r2" / "best_model.pt")
    ap.add_argument("--baseline", type=Path, default=ROOT / "cnn" / "runs" / "policy_r2" / "best_model.pt",
                    help="在同一验证集上对比的旧策略网（默认 policy_r2）")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--aug-copies", type=int, default=4)
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--game-cap", type=int, default=60, help="按局封顶的样本数上限（0 关闭）")
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-samples", type=int, default=0, help="调试：只取 N 个训练样本")
    args = ap.parse_args(argv)

    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device))

    train = load_split(args.dirs, args.drop_fast, "train")
    if args.val_dirs:
        val = load_split(args.val_dirs, args.drop_fast, "val")
    else:
        # 没给验证目录：按**局**切一份（同一局绝不同时出现在两边）
        ug = np.unique(train["game"])
        rng = np.random.default_rng(args.seed)
        n_val = max(1, int(round(len(ug) * args.val_ratio))) if len(ug) > 1 else 0
        if n_val <= 0:
            raise RuntimeError("局数太少，无法按局切分验证集")
        val_games = set(ug[rng.permutation(len(ug))[:n_val]].tolist())
        m = np.isin(train["game"], np.fromiter(val_games, dtype=np.int64, count=len(val_games)))
        val = {k: v[m] for k, v in train.items()}
        train = {k: v[~m] for k, v in train.items()}
        print(f"[split] 按局划分：验证 {len(val_games)} 局 / {len(val['ply'])} 样本，"
              f"训练 {len(ug) - len(val_games)} 局 / {len(train['ply'])} 样本")
    if args.max_samples:
        keep = np.random.default_rng(args.seed).permutation(len(train["ply"]))[:args.max_samples]
        train = {k: v[keep] for k, v in train.items()}

    w_tr = game_weights(train["game"], args.game_cap)
    if not args.no_augment and args.aug_copies > 1:
        # 增强前先保留权重，增强后按样本复制
        base_n = len(w_tr)
        train = augment_pi(train, args.aug_copies)
        reps = len(train["ply"]) // base_n
        w_tr = np.tile(w_tr, reps)[:len(train["ply"])]
        print(f"[augment] x{reps} -> {len(train['ply'])} 个训练样本")

    train_loader = DataLoader(PolicyDataset(train, w_tr), batch_size=args.batch_size,
                              shuffle=True, drop_last=False)
    val_loader = DataLoader(PolicyDataset(val, np.ones(len(val["ply"]), dtype=np.float32)),
                            batch_size=256, shuffle=False)

    model = KingdomCNN(num_layers=5, dropout=args.dropout).to(device)
    init_epoch = None
    if args.init_from is not None and Path(args.init_from).is_file():
        ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        init_epoch = ckpt.get("epoch")
        print(f"[init] 从 {args.init_from} 继续训练（epoch {init_epoch}）")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)

    print(f"\n策略网: {count_parameters(model):,} 参数  device={device}  "
          f"train={len(train['ply'])}  val={len(val['ply'])}")
    print(f"权重: 均值 {float(w_tr.mean()):.3f}（按局封顶 cap={args.game_cap}）")

    config = {
        "task": "policy on self-play pi (masked soft-label CE)",
        "dirs": [str(d) for d in args.dirs],
        "val_dirs": ([str(d) for d in args.val_dirs] if args.val_dirs else None),
        "val_ratio": args.val_ratio,
        "drop_fast": args.drop_fast, "epochs": args.epochs,
        "batch_size": args.batch_size, "lr": args.lr, "weight_decay": args.weight_decay,
        "dropout": args.dropout, "aug_copies": max(1, min(args.aug_copies, 4)),
        "augment": not args.no_augment, "game_cap": args.game_cap,
        "init_from": str(args.init_from) if args.init_from else None,
        "seed": args.seed, "pi_cols": PI_COLS,
    }

    history = []
    best = {"ce": float("inf"), "epoch": 0, "row": None}
    bad = 0
    header = ("epoch | train_loss train_acc | val_CE  val_agree val_mass | "
              "agree(1-15/16-30/31-50/51+) | sec")
    print("\n" + header)
    print("-" * len(header))
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep = time.time()
        tot_loss = 0.0
        correct = tot = 0
        for x, mask, idx, vald, w in train_loader:
            x, mask = x.to(device), mask.to(device)
            idx_d, val_d, w_d = idx.to(device), vald.to(device), w.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = masked_soft_ce(logits, mask, idx_d, val_d, w_d)
            loss.backward()
            optimizer.step()
            tot_loss += loss.item() * len(x)
            with torch.no_grad():
                top = logits.masked_fill(~mask, float("-inf")).argmax(dim=1)
                pi_top = idx_d.gather(1, val_d.argmax(dim=1).unsqueeze(1)).squeeze(1)
                correct += (top == pi_top).sum().item()
            tot += len(x)

        ev = evaluate(model, val_loader, device, val["ply"])
        row = {
            "epoch": epoch,
            "train_loss": tot_loss / max(tot, 1), "train_agree": correct / max(tot, 1),
            "val_ce": ev["ce"], "val_agree": ev["agree"], "val_mass": ev["mass"],
            "by_ply": ev["by_ply"],
        }
        history.append(row)
        ply_txt = "/".join(f"{row['by_ply'][k]['agree']:.2f}" for k in ("1-15", "16-30", "31-50", "51+")
                           if k in row["by_ply"])
        print(f"{epoch:5d} | {row['train_loss']:10.4f} {row['train_agree']:9.4f} | "
              f"{row['val_ce']:7.4f} {row['val_agree']:9.4f} {row['val_mass']:8.4f} | "
              f"{ply_txt:26s} | {time.time()-ep:5.1f}")

        state = {"model_state": model.state_dict(), "config": config, "epoch": epoch}
        torch.save(state, args.out_dir / "last_model.pt")
        if row["val_ce"] < best["ce"] - 1e-5:
            best = {"ce": row["val_ce"], "epoch": epoch, "row": row}
            bad = 0
            torch.save(state, args.out_dir / "best_model.pt")
        else:
            bad += 1
            if args.patience and bad >= args.patience:
                print(f"early stop at epoch {epoch}（best {best['epoch']}）")
                break

    elapsed = time.time() - t0
    best_row = best["row"]

    # ------------------------------------------------ 与旧策略网对比（关键）
    results = {
        "best_epoch": best["epoch"], "select_metric": "val_ce",
        "val_ce": round(best_row["val_ce"], 5),
        "val_agree": round(best_row["val_agree"], 5),
        "val_mass": round(best_row["val_mass"], 5),
        "by_ply": best_row["by_ply"],
        "train_samples": int(len(train["ply"])), "val_samples": int(len(val["ply"])),
        "parameters": count_parameters(model), "train_seconds": round(elapsed, 1),
    }
    if args.baseline is not None and Path(args.baseline).is_file():
        print(f"\n=== 和旧策略网对比（同一份验证数据 r2）: {args.baseline} ===")
        base = evaluate_baseline(args.baseline, val, device, val["ply"])
        results["baseline"] = {"path": str(args.baseline),
                               "val_ce": round(base["ce"], 5),
                               "val_agree": round(base["agree"], 5),
                               "val_mass": round(base["mass"], 5),
                               "by_ply": base["by_ply"]}
        print(f"{'模型':<22}{'val_CE':>9}{'一致率':>10}{'π质量':>9}")
        print(f"{'baseline(旧)':<22}{base['ce']:9.4f}{base['agree']:10.4f}{base['mass']:9.4f}")
        print(f"{'new(π训练后)':<22}{best_row['val_ce']:9.4f}{best_row['val_agree']:10.4f}"
              f"{best_row['val_mass']:9.4f}")
        print(f"\n判据：val_CE 下降 且 一致率/π质量 上升 → π 训练有效，可以进下一轮\n"
              f"      若没改善 → 说明这批 π 的判断力本身不足，别再训策略网")

    with open(args.out_dir / "history.csv", "w", encoding="utf-8") as fh:
        keys = ("epoch", "train_loss", "train_agree", "val_ce", "val_agree", "val_mass")
        fh.write(",".join(keys) + "\n")
        for r in history:
            fh.write(",".join(str(r[k]) for k in keys) + "\n")
    metrics = {"config": config, "results": results, "history": history}
    (args.out_dir / "metrics.json").write_text(
        json.dumps(json_safe(metrics), ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out_dir / "results.json").write_text(
        json.dumps(json_safe(results), ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n=== π 训练结果（best epoch {best['epoch']}）===")
    print(f"{'val_CE':>12}: {results['val_ce']}")
    print(f"{'一致率':>10}: {results['val_agree']}")
    print(f"{'π质量':>10}: {results['val_mass']}")
    print(f"saved to: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

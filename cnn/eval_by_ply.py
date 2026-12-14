# cnn/eval_by_ply.py
"""按手数分段统计「策略网络」与「MCTS 策略目标 π」的一致程度。

用途：验证一个猜想——先验在开局准、中后盘退化。
数据来自 self_play.py 落盘的 npz（每手都带 π）。

指标（每个手数分段）：
    一致率  模型的首选着法 == π 的最高访问着法 的比例
    π质量   模型首选着法在 π 里分到的概率（越高说明搜索也认同它）
    CE      -Σ π·log p（交叉熵，越低越好）

用法：
    python cnn/eval_by_ply.py --models cnn/runs/masked5/best_model.pt cnn/runs/policy_r2/best_model.pt `
        --data cnn/runs/selfplay/r1_a cnn/runs/selfplay/r1_b cnn/runs/selfplay/r1_c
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

from cnn.model import KingdomCNN
from self_play import load_games

BUCKETS = ((0, 15, "1-15"), (15, 30, "16-30"),
           (30, 50, "31-50"), (50, 10 ** 9, "51+"))


def build_model(state: dict) -> KingdomCNN:
    """从 checkpoint 的形状推断结构（3 层 / 5 层都能加载）。"""
    conv = sorted((k for k in state if k.startswith("convs.") and k.endswith(".weight")),
                  key=lambda s: int(s.split(".")[1]))
    model = KingdomCNN(in_planes=int(state[conv[0]].shape[1]),
                       num_actions=int(state["fc2.weight"].shape[0]),
                       channels=tuple(int(state[k].shape[0]) for k in conv),
                       hidden=int(state["fc1.weight"].shape[0]))
    model.load_state_dict(state)
    return model


def load_ckpt(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    return build_model(state).to(device).eval()


@torch.no_grad()
def score_model(model, data, device, batch=512):
    """返回逐样本的 (是否一致, π质量, CE)。"""
    n = len(data["action"])
    agree = np.zeros(n, dtype=bool)
    mass = np.zeros(n, dtype=np.float32)
    ce = np.zeros(n, dtype=np.float32)
    ptr = data["pi_ptr"]

    for start in range(0, n, batch):
        stop = min(start + batch, n)
        x = torch.from_numpy(data["planes"][start:stop]).to(device)
        mask = torch.from_numpy(data["mask"][start:stop]).to(device)
        logits = model(x).masked_fill(~mask, float("-inf"))
        top = logits.argmax(dim=1).cpu().numpy()
        logp = torch.log_softmax(logits, dim=1).cpu().numpy()

        for k in range(start, stop):
            idx = data["pi_idx"][ptr[k]:ptr[k + 1]]
            pv = data["pi_val"][ptr[k]:ptr[k + 1]]
            agree[k] = int(top[k - start]) == int(idx[int(pv.argmax())])
            hit = np.flatnonzero(idx == top[k - start])
            mass[k] = float(pv[hit[0]]) if len(hit) else 0.0
            ce[k] = float(-(pv * logp[k - start][idx]).sum())
    return agree, mass, ce


def main():
    ap = argparse.ArgumentParser(description="策略网络按手数分段的一致率")
    ap.add_argument("--models", nargs="+", required=True, help="一个或多个 .pt 权重")
    ap.add_argument("--data", nargs="+", required=True, help="self_play 的 out-dir")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))

    parts = [load_games(d, drop_unfinished=True, drop_fast=1) for d in args.data]
    data = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}
    if data["pi_ptr"][-1] and len(parts) > 1:            # 多目录时重排稀疏偏移
        off, new_ptr = 0, [0]
        for p in parts:
            for i in range(len(p["pi_ptr"]) - 1):
                off += int(p["pi_ptr"][i + 1] - p["pi_ptr"][i])
                new_ptr.append(off)
        data["pi_ptr"] = np.asarray(new_ptr, dtype=np.int64)

    ply = data["ply"].astype(np.int32)
    print(f"样本数 {len(ply)}  设备 {device}\n")

    for path in args.models:
        model = load_ckpt(Path(path), device)
        agree, mass, ce = score_model(model, data, device, args.batch)
        print(f"=== {Path(path).parent.name} ===")
        print("  分段      n     一致率   π质量    CE")
        for lo, hi, name in BUCKETS:
            sel = (ply >= lo) & (ply < hi)
            if sel.sum() == 0:
                continue
            print("  %-6s %6d   %.3f   %.3f   %.3f" %
                  (name, sel.sum(), agree[sel].mean(), mass[sel].mean(), ce[sel].mean()))
        print("  %-6s %6d   %.3f   %.3f   %.3f\n" %
              ("全部", len(ply), agree.mean(), mass.mean(), ce.mean()))


if __name__ == "__main__":
    main()

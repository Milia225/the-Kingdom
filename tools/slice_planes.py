# tools/slice_planes.py
"""把旧的 7 平面权重切片迁移为 6 平面权重（去掉输入通道里的平面 6）。

背景
====
编码已删除平面 6（无吃子手数 / 100），输入从 7 通道变为 6 通道。
旧权重（policy r4/r5、value v4/v7 等）第一层卷积的输入通道数是 7，
形状不兼容，不能直接 load_state_dict；但其余层完全没变，
所以只要把 convs.0.weight 的输入通道切掉最后一维，就能作为新网络的初始化权重。

用法
====
    python tools/slice_planes.py --src cnn/runs/value_v7/best_value.pt ^
                                 --dst cnn/runs/value_v8/init_from_v7_sliced.pt

    # 策略网同理
    python tools/slice_planes.py --src cnn/runs/policy_r5/best_model.pt ^
                                 --dst cnn/runs/policy_r6/init_from_r5_sliced.pt

只改 convs.0.weight 的输入通道维（[out, in, kh, kw] → [out, keep, kh, kw]），
其余 state_dict 条目原样保留；同时保留 checkpoint 里的元信息。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cnn.encoding import NUM_PLANES


def slice_state(state: dict, keep: int) -> tuple[dict, int]:
    """返回 (切片后的 state_dict, 原输入通道数)。"""
    if "convs.0.weight" not in state:
        raise KeyError("checkpoint 里没有 convs.0.weight，无法切片")
    w = state["convs.0.weight"]
    if w.ndim != 4:
        raise ValueError(f"convs.0.weight 形状异常: {tuple(w.shape)}")
    in_ch = int(w.shape[1])
    if in_ch == keep:
        return dict(state), in_ch
    if in_ch < keep:
        raise ValueError(f"原输入通道数 {in_ch} < 目标 {keep}，无法切片")
    new_state = dict(state)
    new_state["convs.0.weight"] = w[:, :keep].contiguous()
    return new_state, in_ch


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="7→6 平面权重切片迁移")
    parser.add_argument("--src", type=Path, required=True, help="旧 checkpoint（如 value_v7/best_value.pt）")
    parser.add_argument("--dst", type=Path, required=True, help="输出的 6 平面初始化 checkpoint")
    parser.add_argument("--keep", type=int, default=NUM_PLANES,
                        help=f"保留前 N 个输入通道（默认 NUM_PLANES={NUM_PLANES}）")
    args = parser.parse_args(argv)

    if not args.src.is_file():
        raise FileNotFoundError(f"源 checkpoint 不存在: {args.src}")
    ckpt = torch.load(args.src, map_location="cpu", weights_only=False)
    is_dict = isinstance(ckpt, dict) and "model_state" in ckpt
    state = ckpt["model_state"] if is_dict else ckpt
    new_state, old_ch = slice_state(state, args.keep)

    if is_dict:
        out = dict(ckpt)
        out["model_state"] = new_state
    else:
        out = new_state
    out_meta = {
        "sliced_from": str(args.src),
        "sliced_old_in_channels": old_ch,
        "sliced_new_in_channels": args.keep,
    }
    if isinstance(out, dict):
        out["slice_meta"] = out_meta

    args.dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.dst)
    print(f"sliced {args.src} ({old_ch} -> {args.keep} input channels)")
    print(f"  convs.0.weight: {tuple(state['convs.0.weight'].shape)} -> "
          f"{tuple(new_state['convs.0.weight'].shape)}")
    print(f"saved: {args.dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

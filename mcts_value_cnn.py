# mcts_value_cnn.py
# MCTS 的**价值网络叶子估值**：用训练好的价值网络给出局面的标量 v。
#
# 它是 ai_mcts.rollout() 的一个替换实现：
#   KINGDOM_VALUE_SOURCE=heuristic  -> 原来的 3 手 rollout + 手写评估（默认）
#   KINGDOM_VALUE_SOURCE=cnn        -> 调用本模块，叶子直接问价值网络
#
# 依赖 torch + cnn.value_model / cnn.encoding，所以只在需要时被延迟导入。
#
# 失败策略：fail-fast。开关打开但权重加载不了 -> 直接抛异常，
# **绝不静默回退**到手写评估（否则你以为在测价值网络，其实测的是旧逻辑）。

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

#: 默认权重路径；可用环境变量 KINGDOM_VALUE_MODEL 覆盖
DEFAULT_MODEL = ROOT / "cnn" / "runs" / "value_v2" / "best_value.pt"

_model = None
_model_path: Path | None = None
_device = None


def resolve_model_path() -> Path:
    """模型路径：环境变量 KINGDOM_VALUE_MODEL > 默认路径。找不到就报错。"""
    env = os.environ.get("KINGDOM_VALUE_MODEL")
    path = Path(env).expanduser() if env else DEFAULT_MODEL
    if not path.is_file():
        raise FileNotFoundError(
            f"找不到价值网络权重: {path}\n"
            f"请用环境变量 KINGDOM_VALUE_MODEL 指向 .pt 文件。")
    return path


def load_model(path: Path | None = None):
    """加载价值网络（进程内只加载一次）。

    层数 / 通道 / hidden / 输入平面数全部从 checkpoint 的形状推断，
    所以 5 层、10 层的权重都能直接加载。
    """
    global _model, _model_path, _device
    path = Path(path) if path is not None else resolve_model_path()
    if _model is not None and _model_path == path:
        return _model

    import torch
    from cnn.value_model import KingdomValueNet, NUM_VALUE_CLASSES

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt

    conv_keys = sorted(
        (k for k in state if k.startswith("convs.") and k.endswith(".weight")),
        key=lambda s: int(s.split(".")[1]))
    if not conv_keys:
        raise ValueError(f"{path} 里没有卷积层权重，不是 KingdomValueNet 的 checkpoint")

    in_planes = int(state[conv_keys[0]].shape[1])
    channels = tuple(int(state[k].shape[0]) for k in conv_keys)
    hidden = int(state["fc1.weight"].shape[0])
    num_classes = int(state["fc2.weight"].shape[0])
    if num_classes != NUM_VALUE_CLASSES:
        raise ValueError(
            f"{path} 的输出是 {num_classes} 类，但价值网络应为 {NUM_VALUE_CLASSES} 类")

    model = KingdomValueNet(in_planes=in_planes, channels=channels, hidden=hidden)
    model.load_state_dict(state)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    _model, _model_path, _device = model, path, device
    return model


def model_info() -> dict:
    """给调试/日志用：当前模型的结构与设备。"""
    model = load_model()
    return {
        "path": str(_model_path),
        "device": str(_device),
        "layers": model.num_layers,
        "channels": list(model.channels),
        "hidden": model.hidden,
        "num_classes": model.num_classes,
        "parameters": sum(p.numel() for p in model.parameters()),
    }


def value(board) -> float:
    """返回**当前行棋方视角**的标量 v ∈ [-1, 1]。

    v = P(win) - P(loss)；和棋按 0 计入。
    调用方（ai_mcts）负责把它换算成黑方胜率。
    """
    import torch
    from cnn.encoding import encode_board

    model = load_model()
    x = torch.from_numpy(encode_board(board)).unsqueeze(0).to(_device)
    v = model.predict_value(x)[0]
    return float(v.detach().cpu())

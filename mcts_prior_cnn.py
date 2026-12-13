# mcts_prior_cnn.py
# MCTS 的**可选策略先验**：用训练好的 CNN 给出各走法的概率。
#
# 它是 ai_mcts_heuristics.priors() 的替换实现之一：
#   ai_mcts_heuristics.PRIOR_SOURCE = 'heuristic'（默认，手写先验）
#   ai_mcts_heuristics.PRIOR_SOURCE = 'cnn'      （启用本模块）
#
# 依赖 torch + cnn.model / cnn.encoding，所以本模块**只在需要时被延迟导入**：
# 开关是 'heuristic' 时完全不 import torch，引擎启动速度不变。
#
# 失败策略：fail-fast。开关打开但模型加载不了 → 直接抛异常，
# **绝不静默回退**到手写先验（否则你会以为在测网络，其实测的是旧逻辑）。

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

#: 默认权重路径；可用环境变量 KINGDOM_CNN_MODEL 覆盖
DEFAULT_MODEL = ROOT / "cnn" / "runs" / "masked5" / "best_model.pt"

_model = None
_model_path: Path | None = None
_device = None


def resolve_model_path() -> Path:
    """模型路径：环境变量 KINGDOM_CNN_MODEL > 默认路径。找不到就报错。"""
    env = os.environ.get("KINGDOM_CNN_MODEL")
    path = Path(env).expanduser() if env else DEFAULT_MODEL
    if not path.is_file():
        raise FileNotFoundError(
            f"找不到 CNN 权重: {path}\n"
            f"请用环境变量 KINGDOM_CNN_MODEL 指向 .pt 文件。")
    return path


def load_model(path: Path | None = None):
    """加载模型（进程内只加载一次）。

    层数 / 通道 / hidden / 输入平面数全部**从 checkpoint 的形状推断**，
    所以 3 层、5 层、10 层的权重都能直接加载，不需要在代码里写死结构。
    """
    global _model, _model_path, _device
    path = Path(path) if path is not None else resolve_model_path()
    if _model is not None and _model_path == path:
        return _model

    import torch
    from cnn.model import KingdomCNN

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt

    conv_keys = sorted(k for k in state if k.startswith("convs.") and k.endswith(".weight"))
    if not conv_keys:
        raise ValueError(f"{path} 里没有卷积层权重，不是 KingdomCNN 的 checkpoint")
    in_planes = int(state[conv_keys[0]].shape[1])
    channels = tuple(int(state[k].shape[0]) for k in conv_keys)
    hidden = int(state["fc1.weight"].shape[0])
    num_actions = int(state["fc2.weight"].shape[0])

    model = KingdomCNN(in_planes=in_planes, num_actions=num_actions,
                       channels=channels, hidden=hidden)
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
        "parameters": sum(p.numel() for p in model.parameters()),
    }


def cnn_priors(board, moves, player=None):
    """把 ``moves``（合法走法）映射成概率分布 ``{Move: p}``，和为 1。

    只在传入的合法走法上归一化：网络对非法动作也可能给高分，必须在推理时
    自己屏蔽掉（训练用的是 masked CE，推理没有自动屏蔽）。
    """
    if not moves:
        return {}
    if len(moves) == 1:
        return {moves[0]: 1.0}

    import torch
    from cnn.encoding import encode_board, encode_move

    model = load_model()
    x = torch.from_numpy(encode_board(board)).unsqueeze(0).to(_device)
    with torch.no_grad():
        probs = model.predict_proba(x)[0].detach().cpu().numpy()

    idx = [encode_move(mv) for mv in moves]
    picked = probs[idx]
    total = float(picked.sum())
    if total <= 0.0:                      # 极端兜底：全 0 就当均匀
        uniform = 1.0 / len(moves)
        return {mv: uniform for mv in moves}
    return {mv: float(p) / total for mv, p in zip(moves, picked)}

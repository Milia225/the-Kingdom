# cnn/ai.py
"""把卷积策略网络接到统一 AI 分发层（``agent.select_move``）。

难度不是换模型，而是换搜索力度——三档共用同一份训练好的权重：

* ``cnn_basic``    策略网络直接给出概率最高的合法着法；
* ``cnn_advanced`` 对概率前 4 的着法各做一步前瞻，挑对手最难受的一手；
* ``cnn_master``   对概率前 8 的着法各做两步前瞻（我方一着 + 对手一着）。

torch 与模型只在真正轮到 CNN AI 走子时才导入/加载，启动 GUI 不需要 torch。
"""

from __future__ import annotations

import math
import os
import time
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: 环境变量可覆盖默认权重路径（设置界面里的输入优先级更高）
MODEL_PATH_ENV = 'KINGDOM_CNN_MODEL'

#: 默认的权重查找顺序：新训练的默认路径在前，兼容旧的三层模型目录
DEFAULT_MODEL_CANDIDATES = (
    ROOT / 'cnn' / 'runs' / 'masked' / 'best_model.pt',
    ROOT / 'cnn' / 'runs' / 'best_model.pt',
    ROOT / 'cnn' / 'runs' / 'masked' / 'last_model.pt',
)

CNN_BASIC = 'cnn_basic'
CNN_ADVANCED = 'cnn_advanced'
CNN_MASTER = 'cnn_master'

#: 每档难度对应的搜索宽度、前瞻步数与最长思考时间（秒）
CNN_LEVELS = {
    CNN_BASIC: dict(width=1, depth=1, time_limit=0.5, opponent_weight=0.6),
    CNN_ADVANCED: dict(width=4, depth=1, time_limit=1.5, opponent_weight=0.6),
    CNN_MASTER: dict(width=8, depth=2, time_limit=3.0, opponent_weight=0.6),
}

CNN_LEVEL_DESCRIPTIONS = {
    CNN_BASIC: 'CNN 直选：直接走网络概率最高的合法着法，速度最快。',
    CNN_ADVANCED: 'CNN 初级搜索：对前 4 候选各看对手一步，再挑最优。',
    CNN_MASTER: 'CNN 深度搜索：对前 8 候选各看两步，思考时间最长。',
}

TRAIN_HINT = 'python cnn/train.py'


def resolve_model_path(path=None, must_exist: bool = False) -> Path:
    """按“界面输入 > 环境变量 > 默认位置”的顺序找权重文件。

    ``must_exist=False`` 时即使没找到也返回第一个候选路径，供界面显示；
    ``must_exist=True`` 时找不到会给出带训练命令的中文提示。
    """
    candidates = []
    for raw in (path, os.environ.get(MODEL_PATH_ENV)):
        if not raw:
            continue
        expanded = os.path.expandvars(str(raw).strip())
        if not expanded:
            continue
        candidate = Path(expanded).expanduser()
        if not candidate.is_absolute():
            candidate = ROOT / candidate
        candidates.append(candidate)
    candidates.extend(DEFAULT_MODEL_CANDIDATES)

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    if must_exist:
        raise FileNotFoundError(
            '找不到 CNN 模型权重（.pt 文件）。请先在工程根目录运行 '
            f'`{TRAIN_HINT}` 训练，或在设置界面点“浏览”选择已有权重。'
        )
    return candidates[0] if candidates else DEFAULT_MODEL_CANDIDATES[0]


@lru_cache(maxsize=4)
def _load_model(path_str: str, mtime_ns: int, device_name: str):
    """加载 checkpoint，并按权重实际的卷积层数构造模型（兼容 3 层旧权重）。"""
    import torch

    from cnn.model import KingdomCNN

    device = torch.device(device_name)
    checkpoint = torch.load(path_str, map_location=device, weights_only=False)
    state = checkpoint.get('model_state', checkpoint) if isinstance(checkpoint, dict) else checkpoint
    if not isinstance(state, dict):
        raise ValueError(f'权重文件格式无法识别：{path_str}')

    conv_indices = {int(k.split('.')[1]) for k in state
                    if k.startswith('convs.') and k.endswith('.weight')}
    if not conv_indices:
        raise ValueError(f'权重文件里没有卷积层参数：{path_str}')
    model = KingdomCNN(
        in_planes=int(state['convs.0.weight'].shape[1]),
        num_actions=int(state['fc2.bias'].shape[0]),
        num_layers=len(conv_indices),
    )
    model.load_state_dict(state)
    model.eval()
    return model, device


def _legal_probabilities(model, board, device, legal, player=None) -> dict:
    """策略网络在合法动作上的概率分布（非法动作先掩码再重新归一化）。"""
    import torch

    from cnn.encoding import encode_board, encode_move, legal_mask

    if not legal:
        return {}
    x = torch.from_numpy(encode_board(board)).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = model.predict_proba(x)[0].cpu()
    mask = torch.from_numpy(legal_mask(board, player=player, legal_moves=legal))
    probs = probs.masked_fill(~mask, 0.0)
    total = float(probs.sum().item())
    if total > 0:
        probs = probs / total
    else:  # 极端情况：网络给所有合法动作的概率都极小，退化为均匀分布
        for move in legal:
            probs[encode_move(move)] = 1.0 / len(legal)
    return {move: float(probs[encode_move(move)].item()) for move in legal}


def _terminal_score(board, player) -> float | None:
    """模拟局面若已终局则返回绝对视角的分数，否则返回 None。"""
    over, winner = board.is_game_over(check_clock=False)
    if not over:
        return None
    if winner is None:
        return 0.0
    return 20.0 if winner == player else -20.0


def _lookahead_score(model, board, player, move, own_prob, device,
                     depth: int, opponent_weight: float) -> float:
    """给候选着法打分：自身策略概率 + 对手最佳应对的难度（可选第二层）。"""
    base = math.log(max(own_prob, 1e-12))

    after = board.clone()
    after.stop_clock()
    after.do_move(move)
    terminal = _terminal_score(after, player)
    if terminal is not None:
        return base + terminal

    replies = after.get_legal_moves(after.current_player)
    if not replies:
        return base + 20.0
    reply_probs = _legal_probabilities(model, after, device, replies,
                                       after.current_player)
    best_reply = max(replies, key=lambda m: reply_probs[m])
    # 对手最强的一手概率越低，说明我方这一手越难应付
    score = base - opponent_weight * math.log(max(reply_probs[best_reply], 1e-12))

    if depth >= 2:
        after_reply = after.clone()
        after_reply.stop_clock()
        after_reply.do_move(best_reply)
        terminal2 = _terminal_score(after_reply, player)
        if terminal2 is not None:
            return score + terminal2
        our_legal = after_reply.get_legal_moves(after_reply.current_player)
        if our_legal:
            our_probs = _legal_probabilities(model, after_reply, device,
                                             our_legal, after_reply.current_player)
            score += max(math.log(max(p, 1e-12)) for p in our_probs.values())
    return score


def select_move(board, player, level: str = CNN_ADVANCED,
                time_limit: float | None = None, model_path=None):
    """CNN AI 的统一入口；无合法走法返回 None，与 ``agent.select_move`` 一致。"""
    legal = board.get_legal_moves(player)
    if not legal:
        return None
    if len(legal) == 1:
        return legal[0]

    import torch

    cfg = CNN_LEVELS.get(level, CNN_LEVELS[CNN_ADVANCED])
    path = resolve_model_path(model_path, must_exist=True)
    device_name = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, device = _load_model(str(path), path.stat().st_mtime_ns, device_name)

    probs = _legal_probabilities(model, board, device, legal, player)
    ranked = sorted(legal, key=lambda m: (-probs[m], repr(m)))
    if cfg['width'] <= 1:
        return ranked[0]

    budget = cfg['time_limit'] if time_limit is None else min(
        float(time_limit), cfg['time_limit'])
    deadline = time.monotonic() + max(0.05, budget)
    best_move = ranked[0]
    best_score = -math.inf
    for i, move in enumerate(ranked[:cfg['width']]):
        if i and time.monotonic() >= deadline:
            break
        score = _lookahead_score(model, board, player, move, probs[move],
                                 device, cfg['depth'], cfg['opponent_weight'])
        if score > best_score:
            best_move, best_score = move, score
    return best_move


__all__ = [
    'CNN_BASIC', 'CNN_ADVANCED', 'CNN_MASTER', 'CNN_LEVELS',
    'CNN_LEVEL_DESCRIPTIONS', 'MODEL_PATH_ENV', 'resolve_model_path',
    'select_move',
]

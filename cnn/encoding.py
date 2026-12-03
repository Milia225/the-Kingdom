# cnn/encoding.py
"""国王与大臣棋：卷积神经网络输入特征平面与动作空间编码。

设计说明
========
* 输入张量形状 ``(NUM_PLANES, 9, 5)``，与棋盘 9 行 x 5 列逐格对应；
* 特征平面共 7 个（作业要求"至少 3 个"）：

  ==== ============ ==========================================
  序号 名称         取值
  ==== ============ ==========================================
  0    黑子         1 = 黑棋（国王）
  1    白子         1 = 白棋（大臣）
  2    有效点掩码   1 = 该格是棋盘交叉点，0 = 格点外
  3    行棋方       全 1 = 黑方行棋，全 0 = 白方行棋
  4    预备白子     白方未上盘的预备子数 / 16
  5    黑方吃子     黑方累计吃掉的白子数 / 11
  6    无吃子手数   距上次黑方吃子的手数 / 100
  ==== ============ ==========================================

* 动作空间（共 ``37*37 + 37 = 1406`` 类）：

  * 放置：``0 ~ 36``，白方布子阶段把 1 颗预备白子放到第 i 个有效点；
  * 走子：``37 + 起点*37 + 终点``，含普通移动与跳吃。

  所有动作都落在 37 个有效交叉点上，配合 :func:`legal_mask` 在推理时
  屏蔽非法动作即可。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from goboard_slow import VALID_POINTS
from gotypes import Move, Player, Point

# ---------------------------------------------------------------- 棋盘常量
BOARD_ROWS = 9
BOARD_COLS = 5

#: 固定顺序的有效交叉点（按行、列排序），保证多次运行索引一致
VALID_POINTS_SORTED = sorted(VALID_POINTS, key=lambda p: (p.row, p.col))
POINT_INDEX = {p: i for i, p in enumerate(VALID_POINTS_SORTED)}
NUM_POINTS = len(VALID_POINTS_SORTED)          # 37

# ---------------------------------------------------------------- 特征平面
NUM_PLANES = 7
PLANE_NAMES = (
    "黑子",
    "白子",
    "有效点掩码",
    "行棋方",
    "预备白子",
    "黑方吃子",
    "无吃子手数",
)

# ---------------------------------------------------------------- 动作空间
NUM_ACTIONS = NUM_POINTS * NUM_POINTS + NUM_POINTS   # 1406
PLACEMENT_OFFSET = 0
MOVE_OFFSET = NUM_POINTS                             # 37


def encode_board(board) -> np.ndarray:
    """把 ``Board`` 编码成 ``(7, 9, 5)`` 的 float32 特征张量。

    只读取棋盘状态，不修改棋盘；计时字段不参与编码。
    """
    planes = np.zeros((NUM_PLANES, BOARD_ROWS, BOARD_COLS), dtype=np.float32)

    # 平面 2：有效交叉点掩码（其余平面在非法格上天然为 0）
    for p in VALID_POINTS_SORTED:
        planes[2, p.row, p.col] = 1.0

    # 平面 0 / 1：黑白棋子
    for p in VALID_POINTS_SORTED:
        piece = board.get(p)
        if piece is Player.black:
            planes[0, p.row, p.col] = 1.0
        elif piece is Player.white:
            planes[1, p.row, p.col] = 1.0

    # 平面 3：行棋方（黑 = 1，白 = 0）
    if board.current_player is Player.black:
        planes[3, :, :] = 1.0

    # 平面 4~6：规则相关的全局标量，归一化后铺满整张平面
    planes[4, :, :] = board.white_reserve / 16.0
    planes[5, :, :] = board.white_captured / 11.0
    planes[6, :, :] = min(board.no_capture_plies, 100) / 100.0

    return planes


def encode_move(move: Move) -> int:
    """把一个 ``Move`` 映射到 ``[0, NUM_ACTIONS)`` 的动作下标。"""
    if move.is_placement:
        return PLACEMENT_OFFSET + POINT_INDEX[move.place]
    return (MOVE_OFFSET
            + POINT_INDEX[move.start] * NUM_POINTS
            + POINT_INDEX[move.end])


def decode_action(index: int) -> Move:
    """把动作下标还原为 ``Move``（用于把网络输出解释成具体走法）。"""
    if not 0 <= index < NUM_ACTIONS:
        raise ValueError(f"动作下标越界: {index}")
    if index < MOVE_OFFSET:
        return Move(place=VALID_POINTS_SORTED[index])
    rest = index - MOVE_OFFSET
    start = VALID_POINTS_SORTED[rest // NUM_POINTS]
    end = VALID_POINTS_SORTED[rest % NUM_POINTS]
    return Move(start, end)


def action_to_text(index: int) -> str:
    """动作下标 -> 便于阅读的中文描述，例如 ``(6,2) -> (4,2)``。"""
    move = decode_action(index)
    if move.is_placement:
        return f"放置白子 @ {tuple(move.place)}"
    return f"{tuple(move.start)} -> {tuple(move.end)}"


def legal_mask(board, player=None, legal_moves=None) -> np.ndarray:
    """构造 ``(NUM_ACTIONS,)`` 的布尔掩码：合法动作位置为 True。

    参数
    ----
    board : Board
    player : Player, 可选；默认使用 ``board.current_player``
    legal_moves : list[Move], 可选；已算好的合法走法，避免重复计算
    """
    if player is None:
        player = board.current_player
    if legal_moves is None:
        legal_moves = board.get_legal_moves(player)
    mask = np.zeros(NUM_ACTIONS, dtype=bool)
    for move in legal_moves:
        mask[encode_move(move)] = True
    return mask


def summarize_mask(mask: np.ndarray) -> int:
    """合法动作数量（用于报告平均分支因子）。"""
    return int(np.count_nonzero(mask))


__all__ = [
    "BOARD_ROWS", "BOARD_COLS", "NUM_PLANES", "PLANE_NAMES",
    "VALID_POINTS_SORTED", "POINT_INDEX", "NUM_POINTS",
    "NUM_ACTIONS", "encode_board", "encode_move", "decode_action",
    "action_to_text", "legal_mask", "summarize_mask",
]

# ai_common.py
# 棋盘级公共工具（与任何 AI 策略无关）：快速克隆 + 局面指纹 + 常量转发。
#
# 拆分后的层次（越往下越稳定）：
#   gotypes / goboard_slow   游戏规则真相
#   features.py              「事实层」：邻居、跳吃、可吃性、紧迫度整形（零权重）
#   ai_common.py（本文件）    棋盘级工具 + 旧名字兼容
#   ds_eval.py / mcts_eval.py 两套**互不相干**的评估权重
#   ai_advanced.py           深度搜索（用 ds_board + ds_eval）
#   ai_mcts.py / ai_mcts_heuristics.py  MCTS（用 Board + mcts_eval + features）
#
# 本文件不再包含任何评估权重；`URGENCY_*` 只是为了让旧脚本还能 import 到，
# 真正生效的是 ds_eval / mcts_eval 各自的那一份。

from gotypes import Player, Point, Move
from goboard_slow import Board, VALID_POINTS, ADJACENCY, NO_CAPTURE_PLY_LIMIT
from features import (JUMP_PATTERNS, JUMP_PATTERN_SET, capture_midpoint,
                      is_capture_move, is_white_capturable, empty_neighbors,
                      urgency)

INF = float('inf')

# 旧名字（拆分前 ai_common 里是唯一定义处）
_JUMP_PATTERNS = JUMP_PATTERNS
_JUMP_PATTERN_SET = JUMP_PATTERN_SET

# 兼容用：旧脚本 / 旧 AI 模块会 import 这两个名字。它们**不参与任何搜索决策**，
# 真正生效的整形参数分别在 ds_eval.URGENCY_START / mcts_eval.URGENCY_START。
URGENCY_START = 40
URGENCY_MAX = 1.0


def _fast_clone(board: Board):
    """快速克隆棋盘（绕过 Board.__init__，给 MCTS / 初级 AI / 旧代码用）。

    注意：本函数**手工复制** Board 的内部字段，与 goboard_slow.Board 的实现强耦合。
    它依赖 Board 的以下字段：
        grid / current_player / white_reserve / white_reserve_initial /
        white_captured / no_capture_plies / state_counts / repeat_limit / _pos_cache
    以及 copy_clock_from() 方法。
    **goboard_slow.py 只要有字段增删或语义变化，就必须同步修改这里**。

    深度搜索（ai_advanced）**不再使用**本函数：它用 ds_board.DSBoard 的 make/unmake，
    因此 Board 的字段变动不会影响高级 AI 的棋力（只会影响 MCTS）。
    """
    new_board = Board.__new__(Board)
    new_board.grid = [row[:] for row in board.grid]
    new_board.current_player = board.current_player
    new_board.white_reserve = board.white_reserve
    new_board.white_reserve_initial = getattr(board, 'white_reserve_initial', 15)
    new_board.white_captured = board.white_captured
    new_board.no_capture_plies = board.no_capture_plies
    # 重复次数表必须复制，不能共享：搜索里的 do_move 会往里面写
    new_board.state_counts = dict(getattr(board, 'state_counts', {}))
    new_board.repeat_limit = getattr(board, 'repeat_limit', 0)
    new_board._pos_cache = None
    new_board.copy_clock_from(board)
    return new_board


def _pos_key(board: Board):
    """局面键（含行棋方与关键计数），旧接口。

    注意：本函数与 Board.position_key() 的信息一致但**不包含 no_capture_plies**，
    与 goboard_slow 的重复判定口径相同。深度搜索已改用 ds_board 的 Zobrist 指纹
    （并把 no_capture_plies 放进置换表键）。
    """
    grid = tuple(tuple(row) for row in board.grid)
    return (grid, board.current_player, board.white_reserve,
            board.white_captured)


# ===== 旧名字转发（拆分前这些函数就定义在本文件里）=====

def _is_capture_move(board, move: Move):
    return is_capture_move(board, move)


def _is_white_capturable(board, point: Point):
    return is_white_capturable(board, point)


def _empty_neighbors(board, point: Point):
    return empty_neighbors(board, point)


def _urgency(board: Board):
    """旧接口：紧迫度 ∈ [0,1]。整形参数用 URGENCY_START（兼容值 40）。"""
    return urgency(board.no_capture_plies, URGENCY_START, NO_CAPTURE_PLY_LIMIT)

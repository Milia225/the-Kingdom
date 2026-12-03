# ai_common.py
# AI 层公共部件：跳吃位移模式 + 与具体 AI 实现无关的小工具函数。
#
# 本文件是 AI 层的最底层：只依赖 gotypes / goboard_slow，
# 不 import ai_eval / ai_advanced / ai_beginner / ai_mcts / ai_mcts_heuristics，
# 因此任何 AI 模块都可以引用它而不会造成循环导入。

from gotypes import Player, Point, Move
from goboard_slow import Board, VALID_POINTS, ADJACENCY, NO_CAPTURE_PLY_LIMIT

# 跳吃的几种位移模式
_JUMP_PATTERNS = [(2, 0), (0, 2), (2, 2), (0, 4)]
_JUMP_PATTERN_SET = set(_JUMP_PATTERNS)

INF = float('inf')

# ===== 计数紧迫度：无吃子手数 → 紧迫度的整形参数 =====
# 这两个参数只参与 _urgency() 的映射，所以跟着 _urgency 放在本文件；
# ai_eval.py 会从这里导入并转发，ai_eval.URGENCY_START / ai_eval.URGENCY_MAX 依然可用。
URGENCY_START = 40         # 无吃子手数超过该值开始施加紧迫度
URGENCY_MAX = 1.0


def _fast_clone(board: Board):
    """快速克隆棋盘（绕过 Board.__init__，搜索里高频调用）。

    注意：本函数**手工复制** Board 的内部字段，与 goboard_slow.Board 的实现强耦合。
    它依赖 Board 的以下字段：
        grid / current_player / white_reserve / white_reserve_initial /
        white_captured / no_capture_plies / state_counts / repeat_limit / _pos_cache
    以及 copy_clock_from() 方法。
    **goboard_slow.py 只要有字段增删或语义变化，就必须同步修改这里**，
    否则搜索/克隆出来的棋盘会和真实棋盘静默不一致（棋力下降但很难察觉）。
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


def _is_capture_move(board: Board, move: Move):
    if move.is_placement:
        return False
    dr = move.end.row - move.start.row
    dc = move.end.col - move.start.col
    if (abs(dr), abs(dc)) not in _JUMP_PATTERN_SET:
        return False
    mid_r = (move.start.row + move.end.row) // 2
    mid_c = (move.start.col + move.end.col) // 2
    return board.grid[mid_r][mid_c] == Player.white


def _is_white_capturable(board: Board, point: Point):
    for src in ADJACENCY[point]:
        if board.get(src) != Player.black:
            continue
        dr = point.row - src.row
        dc = point.col - src.col
        target = Point(point.row + dr, point.col + dc)
        if target in VALID_POINTS and board.get(target) is None:
            if target in ADJACENCY[point]:
                return True
    return False


def _empty_neighbors(board: Board, point: Point):
    return sum(1 for nb in ADJACENCY[point] if board.get(nb) is None)


def _urgency(board: Board):
    """计数紧迫度 ∈ [0, 1]：无吃子手数越接近 100 越大。"""
    plies = board.no_capture_plies
    if plies <= URGENCY_START:
        return 0.0
    span = max(1, NO_CAPTURE_PLY_LIMIT - URGENCY_START)
    return min(URGENCY_MAX, (plies - URGENCY_START) / span)


def _pos_key(board: Board):
    """局面键（含行棋方与关键计数），用于重复局面统计。"""
    grid = tuple(tuple(row) for row in board.grid)
    return (grid, board.current_player, board.white_reserve,
            board.white_captured)

# features.py
# 「事实层」：只描述盘面上客观存在的东西，**不含任何权重 / 分值**。
#
# 为什么单独一层：
#   以前 ai_eval._score_common 里既有"事实"（黑方几个走法、几颗白子）又有"权重"（该值多少分），
#   深度搜索和 MCTS 的两个入口共用同一个函数，于是改任何一个权重两边一起变。
#   现在事实统一放这里，两套 AI 各自在自己的 *_eval.py 里持有权重表：
#       ds_eval.py    → 深度搜索的权重（唯一）
#       mcts_eval.py  → MCTS 的权重（唯一）
#
# 依赖边界：只 import gotypes / goboard_slow，不 import 任何 AI 模块。
# 改动本文件会同时影响两套 AI —— 因此这里只允许放"客观事实"，不放任何可调参数。

from gotypes import Player, Point
from goboard_slow import VALID_POINTS, ADJACENCY, NO_CAPTURE_PLY_LIMIT, NO_CAPTURE_IS_WIN

# 跳吃的几种位移模式（与 goboard_slow.do_move 的吃子判定一致）
JUMP_PATTERNS = ((2, 0), (0, 2), (2, 2), (0, 4))
JUMP_PATTERN_SET = frozenset(JUMP_PATTERNS)


def capture_midpoint(start: Point, end: Point):
    """若 start→end 是跳吃几何形状，返回被跨越点的坐标；否则返回 None。"""
    dr = end.row - start.row
    dc = end.col - start.col
    if (abs(dr), abs(dc)) not in JUMP_PATTERN_SET:
        return None
    return Point((start.row + end.row) // 2, (start.col + end.col) // 2)


def is_capture_move(board, move) -> bool:
    """这一步是否真的吃掉一颗白子（几何上是跳吃 + 中点确实是白子）。"""
    if move.is_placement:
        return False
    mid = capture_midpoint(move.start, move.end)
    if mid is None:
        return False
    return board.grid[mid.row][mid.col] is Player.white


def is_white_capturable(board, point: Point) -> bool:
    """位于 point 的白子，是否正处于"下一步会被黑方跳吃"的状态。"""
    for src in ADJACENCY[point]:
        if board.get(src) is not Player.black:
            continue
        dr = point.row - src.row
        dc = point.col - src.col
        target = Point(point.row + dr, point.col + dc)
        if target in VALID_POINTS and board.get(target) is None:
            if target in ADJACENCY[point]:
                return True
    return False


def empty_neighbors(board, point: Point) -> int:
    """point 周围还有几个空点（机动性/气）。"""
    return sum(1 for nb in ADJACENCY[point] if board.get(nb) is None)


def white_count(board) -> int:
    """盘上白子数（白方的包围材料）。"""
    return sum(1 for p in VALID_POINTS if board.get(p) is Player.white)


def black_mobility(board) -> int:
    """黑方合法走法数（白方的"封堵进度"就是 16 → 0）。"""
    return len(board.get_legal_moves(Player.black))


def urgency(plies: int, start: int, limit: int = NO_CAPTURE_PLY_LIMIT) -> float:
    """无吃子倒计时 → [0,1] 的紧迫度。

    **整形参数 start 由调用方（各自的 *_eval.py）提供**，本函数不带任何默认权重，
    这样两套 AI 可以各自决定"从第几手开始着急"而互不影响。

    NO_CAPTURE_IS_WIN 关闭（默认：100 手无吃子不判黑胜）时，倒计时不再对应胜负资源，
    紧迫度恒为 0，手写评估/先验不会再把“拖满 100 手”当成收益。
    """
    if not NO_CAPTURE_IS_WIN:
        return 0.0
    if plies <= start:
        return 0.0
    span = max(1, limit - start)
    value = (plies - start) / span
    return 1.0 if value > 1.0 else value

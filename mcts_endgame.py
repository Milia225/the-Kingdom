# mcts_endgame.py
# MCTS 的**终局完全枚举**：当局面已经贴近结束时，不再用 MCTS 采样"猜"，
# 而是把胜负枚举清楚，直接把答案给出来。
#
# 为什么需要它：
#   MCTS 只有 4~6 层树，它给出的值是叶子估值的平均。在"只差一两手就封死"的位置上，
#   平均值最不可靠（错一手结果就翻转），而这恰恰是白方最容易松手的地方。
#   枚举把这一段从"猜"变成"算"——这是真正延长视野，而不是修评估。
#
# 为什么只放在**根节点**（不放在叶子上）：
#   实测一次完整枚举约 31 µs/节点；如果每个叶子都跑，一次搜索会被它吃光
#   （0.5s 里只跑得出 200 多次模拟，比不加速还慢）。而"终局需要精确"这件事
#   在一整步棋里只发生一次——放在根上，一次决策只付一次代价。
#
# 触发条件：
#   ENDGAME_ENABLED 打开 且 黑方合法走法数 ≤ ENDGAME_TRIGGER_MOB。
#   不满足、或者没证出任何结果 → 返回 None，调用方照常跑 MCTS。
#
# 依赖边界：只 import ds_board（搜索用棋盘 + make/unmake）与 goboard_slow / gotypes。
#   - 不 import 任何 AI 模块；
#   - 对 ds_board 只做**只读使用**（自己新建棋盘实例，不碰 ai_advanced 的任何状态），
#     因此本模块的改动不可能影响高级 AI 的棋力。

from gotypes import Player
from goboard_slow import WHITE_CAPTURES_TO_WIN, NO_CAPTURE_PLY_LIMIT   # noqa: F401
from ds_board import DSBoard, BLACK, WHITE
import time

ENDGAME_ENABLED = True         # 总开关
ENDGAME_TRIGGER_MOB = 3        # 黑方合法走法 ≤ 此值才启用（局面贴着终局）
ENDGAME_MAX_PLY = 8            # 枚举最多往前看几手
ENDGAME_NODE_LIMIT = 4000      # 节点预算（约 0.1 秒）；真正卡的是 deadline


class _OutOfBudget(Exception):
    """节点预算用尽（内部信号，不对外抛出）。"""


class _BoardView:
    """给 DSBoard.from_board 的轻量视图。

    故意**不带整局**的 state_counts：那份字典有上百个键，from_board 要逐个换算
    Zobrist 指纹（几百微秒），而枚举只有几手深，历史局面不可能在视野内再次出现。
    只带当前局面一次，足以让枚举内部自己的重复判和生效。
    """

    __slots__ = ('grid', 'current_player', 'white_reserve', 'white_captured',
                 'no_capture_plies', 'repeat_limit', 'state_counts')

    def __init__(self, board):
        self.grid = board.grid
        self.current_player = board.current_player
        self.white_reserve = board.white_reserve
        self.white_captured = board.white_captured
        self.no_capture_plies = board.no_capture_plies
        self.repeat_limit = getattr(board, 'repeat_limit', 0)
        self.state_counts = {board.position_key(): 1}


def _solve(b, ply_left, budget):
    """negamax 完全枚举（黑方视角）。

    返回 1（黑必胜）/ -1（白必胜）/ 0（和棋）/ None（未定）。
    "未定"= 深度用完 / 预算不够 / 存在无法判定的分支。

    只做**证明**：黑方（max）节点只有在某个子节点被证成 1 时才返回 1；
    白方（min）节点同理。所以返回 ±1 都可信，None 表示"不知道"。
    """
    moves = b.legal()                      # 一次生成，下面 game_over / 展开都用它
    over, winner = b.game_over(moves)
    if over:
        if winner == BLACK:
            return 1
        if winner == WHITE:
            return -1
        return 0
    if ply_left <= 0:
        return None
    budget[0] -= 1
    if budget[0] <= 0:
        raise _OutOfBudget

    if b.current == BLACK:
        unknown = False
        best = -2
        for code in moves:
            b.make(code)
            try:
                v = _solve(b, ply_left - 1, budget)
            finally:
                b.unmake()
            if v == 1:
                return 1                   # 找到一条黑方必胜线，立刻成立
            if v is None:
                unknown = True
            elif v > best:
                best = v
        return None if unknown else best

    unknown = False
    best = 2
    for code in moves:
        b.make(code)
        try:
            v = _solve(b, ply_left - 1, budget)
        finally:
            b.unmake()
        if v == -1:
            return -1                      # 找到一条白方必胜线，立刻成立
        if v is None:
            unknown = True
        elif v < best:
            best = v
    return None if unknown else best


def _dest_index(code):
    """ds_board 走法编码 → 落点索引（落子 = place，走子/跳吃 = end）。"""
    if code < 0:
        return -code - 1
    return code % 45


def exact_root_move(board, player, black_legal=None, deadline=None):
    """在根节点上做一次终局分析。

    返回 (走法, 黑方胜率) 或 None：
      - 只要**证明**了某个走法能让 `player` 取胜，立刻返回它（这就是必胜着法）；
      - 或者所有走法都被证清，返回其中对 `player` 最好的一手；
      - 否则返回 None（调用方继续跑 MCTS）。

    black_legal: 黑方合法走法（传入可避免重复生成）；也用来自动排序——
      白方先试“踩在黑方逃逸点上”的走法，因为那才是能立刻证死的着法。
    deadline: 可选的时间上限（time.time() 尺度），超了就放弃，把时间留给 MCTS。
    """
    if not ENDGAME_ENABLED:
        return None
    if black_legal is None:
        black_legal = board.get_legal_moves(Player.black)
    if len(black_legal) > ENDGAME_TRIGGER_MOB:
        return None

    b = DSBoard.from_board(_BoardView(board))
    is_black = player is Player.black
    codes = b.legal(BLACK if is_black else WHITE)
    if not codes:
        return None

    # 决定性走法优先：黑方的逃逸点就是“必须堵住的点”，先试落上去的那几手。
    # 不这样排的话，好的着法会被前面一堆无效走法把预算烧光（实测过：白方一手能赢
    # 的局面反而返回 None，因为 (6,2) 排在第 32 位）。
    targets = set()
    for mv in black_legal:
        p = mv.place if mv.is_placement else mv.end
        targets.add(p.row * 5 + p.col)
    codes.sort(key=lambda c: 0 if _dest_index(c) in targets else 1)

    budget = [ENDGAME_NODE_LIMIT]          # 整次分析共享一个预算
    best_code = None
    best_value = None
    unknown = False
    try:
        for code in codes:
            if deadline is not None and time.time() > deadline:
                return None                # 时间到，留给 MCTS
            b.make(code)
            try:
                v = _solve(b, ENDGAME_MAX_PLY - 1, budget)
            finally:
                b.unmake()
            if v is None:
                unknown = True
                continue
            value = 0.5 * (v + 1.0)         # 1 → 1.0（黑胜）, 0 → 0.5, -1 → 0.0
            if best_value is None:
                best_code, best_value = code, value
            elif (value > best_value) if is_black else (value < best_value):
                best_code, best_value = code, value
            # 已经拿到己方最好结果，不必再看其它走法
            if (is_black and value >= 1.0) or ((not is_black) and value <= 0.0):
                return DSBoard.to_move(code), value
    except _OutOfBudget:
        unknown = True

    if best_code is not None and not unknown:
        return DSBoard.to_move(best_code), best_value   # 全部走法都证清了
    return None

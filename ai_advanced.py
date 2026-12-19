# ai_advanced.py
# 高级 AI（深度搜索）：迭代加深 + PVS(NegaScout) + 置换表 + 杀手/历史启发 + LMR + 静止搜索。
#
# 依赖边界（结构上的解耦保证）：
#   只允许 import ds_board / ds_eval / features / goboard_slow(常量) / gotypes。
#   **不引用 ai_mcts / ai_mcts_heuristics / mcts_eval / ai_common**。
#   因此改 MCTS 或改 MCTS 的评估权重，都不可能影响这里的棋力；
#   反过来改 ds_eval 的权重也不会影响 MCTS（两套权重各自独立定义）。
#
# 与"拆分前"相比，本文件只改了**搜索层**，评估公式（ds_eval.evaluate_black_advanced）
# 与原 ai_eval 的非 steep 口径逐位一致，方便用 evaluate.py 做 A/B 对照。
#
# 搜索层相对旧版的改动：
#   1. 删掉"根节点全平庸就随机选一手"的逻辑（旧版白方几乎每步都触发，等于扔掉搜索结果）；
#   2. 迭代加深用满时间预算（旧版在耗掉 40% 预算时就 break，白扔 60% 时间）；
#   3. 置换表存最佳走法，并把它排到最前面；键里加入 no_capture_plies（旧版漏了，会串味）；
#   4. PVS 零窗口 + 失败重搜；杀手走法 / 历史启发；LMR（白方安静落点降深）；
#   5. 静止搜索：叶子处只要黑方能跳吃就继续算下去，解决"视界效应导致白送子"；
#   6. 棋盘换成 ds_board（make/unmake + Zobrist + int 走法），吞吐约提升一个数量级；
#   7. 胜负分改成 ply 制（旧版带 depth，会污染置换表）。

import time

from gotypes import Player
from goboard_slow import WHITE_CAPTURES_TO_WIN, NO_CAPTURE_PLY_LIMIT, NO_CAPTURE_IS_WIN

from ds_board import DSBoard, BLACK, WHITE, VALID_IDX, CAP_MID
from ds_eval import WIN_SCORE, evaluate_black_advanced

# ===== 搜索参数 =====
SEARCH_TIME_LIMIT = 4.0     # 每步思考时间（秒），调用方可以覆盖
SEARCH_MAX_DEPTH = 18       # 迭代加深上限（实际由时间预算决定）

REPETITION_PENALTY = 0       # 【已废弃】仅保留名字供 agent.py / 旧脚本 import。
# 和棋不再用“扣分”去阻止：判和局面在 negamax 里就是 0 分，
# 于是劣势方会自动求 0（比 -1500 好），优势方会自动避开 0（比 +2000 差），
# 这才是“劣势方宁愿和棋、优势方不愿和棋”的正确做法。
# 原来固定扣 6000 会把 0 分压成 -6000，逼着劣势方宁可输也不和棋。

MATE = WIN_SCORE + 10000    # 必胜/必败分（与 WIN_SCORE 拉开量级，便于判定"已算到绝杀"）
INF = float('inf')

ASPIRATION_START = 120      # 迭代加深的期望窗口半宽
LMR_MIN_DEPTH = 3           # 从该深度开始启用 LMR
LMR_BASE_INDEX = 4          # 前 4 个候选不降深
QSEARCH_MAX_PLY = 10        # 静止搜索最大延伸
TIME_MASK = 255             # 每 256 个节点检查一次时间
TT_MAX_ENTRIES = 1_500_000  # 置换表软上限（超了直接清空，避免长时限吃爆内存）


class _Timeout(Exception):
    """搜索超时（迭代加深会丢弃这一层，用上一层的完整结果）。"""


# 白方落点的静态序：越靠近盘心越先试（只影响排序，不影响评估）
PRE_WHITE = [0] * 45
for _i in VALID_IDX:
    _r, _c = divmod(_i, 5)
    PRE_WHITE[_i] = 6 - (abs(_r - 4) + abs(_c - 2))
del _i, _r, _c

_HIST_SIZE = 2070           # 走法编码范围 [-45, 2024] → 下标 +45


class _Ctx:
    """一次搜索的全部可变状态（放在对象里，保证两局搜索并发时互不干扰）。"""

    __slots__ = ('board', 'deadline', 'tt', 'killers', 'hist',
                 'nodes', 'last_root_score')

    def __init__(self, board, deadline):
        self.board = board
        self.deadline = deadline
        self.tt = {}
        self.killers = [[0, 0] for _ in range(64)]
        self.hist = [0] * _HIST_SIZE
        self.nodes = 0
        self.last_root_score = None


# ================= 公开接口 =================

def advanced_select_move(board, player: Player,
                         time_limit=SEARCH_TIME_LIMIT):
    """为 player 选一手。board 是 goboard_slow.Board（真实对局棋盘，不会被修改）。"""
    legal = board.get_legal_moves(player)
    if not legal:
        return None
    if len(legal) == 1:
        return legal[0]

    b = DSBoard.from_board(board)
    if (b.current == BLACK) != (player is Player.black):
        # 兜底：以调用方给出的行棋方为准
        b.current = BLACK if player is Player.black else WHITE

    budget = max(0.05, float(time_limit))
    start = time.perf_counter()
    ctx = _Ctx(b, start + budget)

    root_moves = b.legal(b.current)
    best_code = _static_first(b, root_moves)
    prev_scores = {}
    depth = 2
    while depth <= SEARCH_MAX_DEPTH:
        t0 = time.perf_counter()
        try:
            code, score, scores = _search_root(ctx, depth, prev_scores)
        except _Timeout:
            break                       # 本层没算完 → 保留上一层的完整结果
        best_code = code
        prev_scores = scores
        elapsed = time.perf_counter() - start
        last = time.perf_counter() - t0
        if abs(score) > WIN_SCORE:
            break                       # 已算到必胜/必败，再深也没意义
        # 预测式停止：下一层大约要 1.7 倍上一层的时间，放不下就收手
        if elapsed + 1.7 * last > budget:
            break
        depth += 1

    return b.to_move(best_code)


def advanced_select_move_depth(board, player: Player, depth: int):
    """固定深度搜索（不按时间截断），用于评估脚本里的“尺子”。

    与 :func:`advanced_select_move` 共用同一套搜索，只是不迭代加深、
    不检查时限，因此不同对局之间的搜索量一致，便于横向比较。
    """
    legal = board.get_legal_moves(player)
    if not legal:
        return None
    if len(legal) == 1:
        return legal[0]

    b = DSBoard.from_board(board)
    if (b.current == BLACK) != (player is Player.black):
        b.current = BLACK if player is Player.black else WHITE

    # deadline 设到很远的未来：_check_time 不会触发，搜索完全由 depth 决定
    ctx = _Ctx(b, time.perf_counter() + 1e9)
    root_moves = b.legal(b.current)
    best_code = _static_first(b, root_moves)
    try:
        best_code, _score, _scores = _search_root(
            ctx, max(1, int(depth)), {})
    except _Timeout:
        pass
    return b.to_move(best_code)


# ================= 根节点 =================

def _static_first(board, moves):
    """兜底走法：一层都没算完时（时限极短）按「中心优先」取一手，保证确定性。"""
    best, best_key = moves[0], -1
    for code in moves:
        idx = -code - 1 if code < 0 else code // 45
        key = PRE_WHITE[idx]
        if key > best_key:
            best, best_key = code, key
    return best


def _search_root(ctx, depth, prev_scores):
    """迭代加深的一层：返回 (最佳走法, 分值, 本层各走法分值/界限)。"""
    b = ctx.board
    moves = list(b.legal(b.current))

    # 排序：上一层搜过的走法（分值降序）优先，其余按静态序
    def key(code):
        value = prev_scores.get(code)
        if value is not None:
            return (0, -value)
        idx = -code - 1 if code < 0 else code // 45
        return (1, -PRE_WHITE[idx])

    moves.sort(key=key)

    # 期望窗口：用上一层的根分值收窄，失败就退回全窗口（安全兜底）
    if ctx.last_root_score is not None and depth >= 4:
        alpha = ctx.last_root_score - ASPIRATION_START
        beta = ctx.last_root_score + ASPIRATION_START
    else:
        alpha, beta = -INF, INF

    while True:
        best_code, best, scores = _root_ab(ctx, depth, moves, alpha, beta)
        if alpha == -INF and beta == INF:
            break
        if best <= alpha or best >= beta:
            alpha, beta = -INF, INF    # 窗口落空 → 全窗口重搜
            continue
        break

    ctx.last_root_score = best
    return best_code, best, scores


def _root_ab(ctx, depth, moves, alpha, beta):
    b = ctx.board
    best_code = moves[0]
    best = -INF
    scores = {}
    first = True

    for code in moves:
        if not (ctx.nodes & TIME_MASK):
            _check_time(ctx)
        b.make(code)
        if first:
            value = -_negamax(ctx, depth - 1, -beta, -alpha, 1)
            first = False
        else:
            value = -_negamax(ctx, depth - 1, -alpha - 1, -alpha, 1)
            if alpha < value < beta:
                value = -_negamax(ctx, depth - 1, -beta, -alpha, 1)
        b.unmake()

        scores[code] = value
        if value > best:
            best = value
            best_code = code
        if value > alpha:
            alpha = value
            if alpha >= beta:
                break
    return best_code, best, scores


# ================= 主搜索 =================

def _negamax(ctx, depth, alpha, beta, ply):
    """PVS + 置换表 + 杀手/历史 + LMR。分值口径 = 当前行棋方视角。"""
    ctx.nodes += 1
    if not (ctx.nodes & TIME_MASK):
        _check_time(ctx)

    b = ctx.board
    # 置换表键里加入「本局面已出现几次」（截断到判和阈值）：
    # 和棋判定是**路径相关**的 —— 同一个盘面在不同历史下“是否已构成判和”不同，
    # 不把次数放进键里，就会出现“某条路径上算出的 0 分被另一条路径拿去用”的串味。
    rc = b.counts.get(b.rep, 0)
    lim = b.repeat_limit
    if lim > 0 and rc > lim:
        rc = lim
    elif lim <= 0:
        rc = 0                    # 不判重复和时，次数不影响分值 → 不发张键、保住命中率
    key = (b.rep, b.no_capture_plies, rc)
    entry = ctx.tt.get(key)
    tt_move = 0
    if entry is not None:
        e_depth, e_flag, e_value, e_move = entry
        tt_move = e_move
        if e_depth >= depth:
            if (e_flag == 0
                    or (e_flag == 1 and e_value <= alpha)
                    or (e_flag == 2 and e_value >= beta)):
                return e_value

    if depth <= 0:
        return _qsearch(ctx, alpha, beta, ply)

    cur = b.current
    legal = b.legal(cur)
    over, winner = b.game_over(legal)
    if over:
        if winner == 0:
            return 0
        return MATE - ply if winner == cur else ply - MATE
    if not legal:
        # 白方无子可动理论上不会成为搜索节点（do_move 会直接跳过白方），兜底走估值
        return _qsearch(ctx, alpha, beta, ply)

    orig_alpha = alpha
    grid = b.grid
    killers = ctx.killers[ply] if ply < 64 else (0, 0)
    hist = ctx.hist

    # ---- 走法排序：置换表走法 → 杀手 → 吃子 → 历史/静态 ----
    scored = []
    add = scored.append
    if cur == BLACK:
        for code in legal:
            if code == tt_move:
                order = 1 << 30
            elif code in killers:
                order = 1 << 28
            else:
                a, d = divmod(code, 45)
                mid = CAP_MID[a][d]
                if mid >= 0 and grid[mid] == WHITE:
                    order = (1 << 24) + hist[code + 45]
                else:
                    order = hist[code + 45]
            add((-order, code))
    else:
        for code in legal:
            if code == tt_move:
                order = 1 << 30
            elif code in killers:
                order = 1 << 28
            else:
                idx = -code - 1 if code < 0 else code // 45
                order = (PRE_WHITE[idx] << 10) + hist[code + 45]
            add((-order, code))
    scored.sort()

    best = -INF
    best_move = 0
    for index, (_, code) in enumerate(scored):
        if code >= 0:
            a, d = divmod(code, 45)
            mid = CAP_MID[a][d]
            is_capture = mid >= 0 and grid[mid] == WHITE
        else:
            is_capture = False

        b.make(code)
        if index == 0:
            value = -_negamax(ctx, depth - 1, -beta, -alpha, ply + 1)
        else:
            reduction = 0
            if (depth >= LMR_MIN_DEPTH and index >= LMR_BASE_INDEX
                    and not is_capture and code not in killers):
                reduction = 1 if index < 10 else 2
            value = -_negamax(ctx, depth - 1 - reduction, -alpha - 1, -alpha, ply + 1)
            if value > alpha and (reduction or value < beta):
                # 零窗口高过 alpha → 补一次全窗口
                value = -_negamax(ctx, depth - 1, -alpha - 1, -alpha, ply + 1)
                if alpha < value < beta:
                    value = -_negamax(ctx, depth - 1, -beta, -alpha, ply + 1)
        b.unmake()

        if value > best:
            best = value
            best_move = code
        if value > alpha:
            alpha = value
            if alpha >= beta:
                if not is_capture and code not in killers:
                    if ply < 64:
                        ctx.killers[ply] = [code, killers[0]]
                    hist[code + 45] += depth * depth
                break

    # ---- 存置换表（fail-soft）----
    if best <= orig_alpha:
        flag = 1
    elif best >= beta:
        flag = 2
    else:
        flag = 0
    ctx.tt[key] = (depth, flag, best, best_move)
    if len(ctx.tt) > TT_MAX_ENTRIES:
        ctx.tt.clear()
    return best


# ================= 静止搜索 =================

def _qsearch(ctx, alpha, beta, ply):
    """叶子处的静止搜索：只有黑方能吃子，所以只延展黑方的跳吃。

    没有这一段时，黑方"下一步就能吃子"在第 horizon 层之外完全不可见，
    白方会反复走出"下完即被吃"的棋（实测旧版深度 1~4 全都如此）。
    """
    ctx.nodes += 1
    if not (ctx.nodes & TIME_MASK):
        _check_time(ctx)

    b = ctx.board
    # 黑胜条件：吃满 11 子（100 手无吃子只在旧规则开关打开时才算黑胜）
    no_capture_win = (NO_CAPTURE_IS_WIN
                      and b.no_capture_plies >= NO_CAPTURE_PLY_LIMIT)
    if b.white_captured >= WHITE_CAPTURES_TO_WIN or no_capture_win:
        return (MATE - ply) if b.current == BLACK else (ply - MATE)

    # 重复局面判和：叶子处也要认（否则“走成和棋”这条线在叶子会被当成普通估值）。
    # 这是“劣势方求 0 分、优势方避 0 分”能生效的前提。
    if b.repeat_limit > 0 and b.counts.get(b.rep, 0) >= b.repeat_limit:
        return 0

    if b.current == WHITE:
        black_legal = b.legal(BLACK)
        if not black_legal:
            return ply - MATE            # 黑方被困 → 白胜
        return -evaluate_black_advanced(b, black_legal)

    black_legal = b.legal(BLACK)
    if not black_legal:
        return ply - MATE                # 黑方被困 → 白胜

    stand = evaluate_black_advanced(b, black_legal)
    if stand >= beta:
        return stand
    if stand > alpha:
        alpha = stand
    if ply >= QSEARCH_MAX_PLY:
        return stand

    grid = b.grid
    best = stand
    for code in black_legal:
        a, d = divmod(code, 45)
        mid = CAP_MID[a][d]
        if mid < 0 or grid[mid] != WHITE:
            continue
        b.make(code)
        value = -_qsearch(ctx, -beta, -alpha, ply + 1)
        b.unmake()
        if value > best:
            best = value
            if value > alpha:
                alpha = value
                if alpha >= beta:
                    break
    return best


def _check_time(ctx):
    if time.perf_counter() > ctx.deadline:
        raise _Timeout


# ================= 向后兼容（旧名字）=================

def _order_moves(board, moves, player: Player):
    """旧接口：给 goboard 的 Move 列表做一个静态排序（外部脚本可能还在用）。

    新搜索内部用的是 int 走法编码，不走这里；保留只是为了不破坏旧调用。
    """
    from features import capture_midpoint
    black_side = (player is Player.black)
    scored = []
    for move in moves:
        priority = 0
        if black_side and not move.is_placement:
            mid = capture_midpoint(move.start, move.end)
            if mid is not None and board.grid[mid.row][mid.col] is Player.white:
                priority = 1000
        elif not black_side and move.is_placement:
            idx = move.place.row * 5 + move.place.col
            priority = PRE_WHITE[idx]
        scored.append((-priority, move))
    scored.sort(key=lambda x: x[0])
    return [m for _, m in scored]

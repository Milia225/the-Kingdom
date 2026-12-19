# ds_eval.py
# 深度搜索**专用**局面评估：一套互补（零和）的分值 + 黑白两组解耦的特征块。
#
# 本文件是深度搜索权重的**唯一定义处**。MCTS 的评估在 mcts_eval.py，两份权重互不相干。
#
# ================== 设计要点（改动记录）==================
# 【为什么最终是"零和 + 特征解耦"，而不是"两套独立分值"】
#   一开始试过让白方用自己的一套分值（evaluate_white_advanced 独立输出），
#   结果 negamax 出现**奇偶层振荡**：056 第 19 手 d8 = +2646、d9 = -302、
#   d10 = +2610、d11 = -185…… 根因是 E_black(s) + E_white(s) ≠ 0 ——
#   同一个盘子，黑方看是 −1100，白方看是 +644，于是叶值落在"黑方层"还是
#   "白方层"就决定了根分值的符号，深度每加一层结论翻转一次。
#   本游戏是严格零和（胜/和/负），所以正确的做法是：
#     · 分值保持互补：V_白 = −V_黑（这样 alpha-beta 的剪枝假设仍然成立）；
#     · 但**特征块解耦**：黑方的目标项和白方的计划项各自成块，白方的项以
#       负系数进入黑方视角（"按白方视角打分、按黑方视角记账"）；
#     · 白方真正的差异放在**搜索层**：根节点排序用 white_order_keys()
#       （填封口点 / 落点安全 / 山里角落），这一层不受零和约束，可以完全按
#       白方的计划写。
# 【占山堡垒】fortress_state()：山口被黑子占住 + 山里没有白子 + 白方预备子用尽
#   ⇒ 白方在规则上永远进不了山，黑方的王永远有走法 ⇒ 白方赢不了。
#   这是精确判定，直接给 ±FORTRESS_RATIO×WIN_SCORE。
# 【去悬崖】旧的 DEAD_MAP（机动≤2 且无吃子就 −0.5×WIN_SCORE）是硬台阶：实测
#   056 第 21~65 手被它连续误判 30 手（实际黑方 B+11）。现在换成平滑的"收网进度"：
#   白方需求 = 安全填格 + 2.5×危险填格，白方供给 = 预备子 + 能一步踏进封口点的白子，
#   相减得 margin，再乘 tanh 变成连续分值，最大幅度只有 0.30×WIN_SCORE。
# 【吃子加速】吃满 11 即胜，所以吃子价值必须递增：在 CAPTURE_VALUE 之外加一条
#   (k/11)^3 的尾巴，原来线性 400/颗让"已吃 5 子=+2000"盖住了所有位置项。
#
# 尺度参考：1 颗白子 = 400 分；位置类项合计应远小于 400；胜负类项（堡垒/收网）在
# 数千到 8.5 万分之间，因此搜索永远优先保证"不会输"，再谈位置。

from math import tanh

from gotypes import Player, Point
from goboard_slow import (VALID_POINTS, ADJACENCY, WHITE_CAPTURES_TO_WIN,
                          NO_CAPTURE_PLY_LIMIT, NO_CAPTURE_IS_WIN)
from features import urgency

WIN_SCORE = 100000

# ===== 黑方视角权重 =====
CAPTURE_VALUE = 400        # 每吃一颗白子
CAPTURE_TAIL = 6000        # 吃子接近 11 时的加速奖励（(k/11)^3 倍）
MOBILITY_VALUE = 8         # 黑方每个合法走法
ESCAPE_THRESHOLD = 5       # 黑方合法走法少于该值才算真正危险
ESCAPE_PENALTIES = (0, 6000, 3500, 1800, 800)   # 下标 = 黑方走法数
ESCAPE_PENALTY = 500       # 【已废弃】保留名字供外部 import
EDGE_PENALTY = 10          # 黑子连线少（角落/边缘）时每缺一条连线
EDGE_PENALTY_SCALE = 1.0   # 0 = 关掉边角惩罚（占山堡垒正好在"边角"，两者会打架）
JUMP_THREAT_VALUE = 80     # 一个可跳吃机会
WHITE_PIECE_VALUE = 2      # 盘上每颗白子（包围材料）

# ===== 收网进度（取代旧的 DEAD_MAP 悬崖）=====
DEAD_MAP_RATIO = 0.0       # 【已废弃】旧悬崖，默认关闭；置 0.5 可回到旧行为
DEAD_ZONE_RATIO = 0.30     # “白方填得起 → 黑方危险”的最大幅度（×WIN_SCORE）
DEAD_ZONE_SAFE = 0.08      # “白方填不死 → 黑方安全”的奖励幅度：**必须远小于吃满 11 子**，
                           #   否则黑方会宁可“安全闲搅”而不去收尾（实测会变成重复和棋）
DEAD_MOB = 3               # 机动 ≤ 该值才进入收网判定
UNSAFE_FILL_MULT = 2.5     # 白方要填"可被跳吃"的格子，成本按几倍算

# ===== 白方计划项（以负系数进入黑方视角）=====
QUIET_SPACE_WEIGHT = 6     # 白方要堵的"安静逃路"
FAKE_TRAP_WEIGHT = 200     # 黑方只剩吃子着法 → 白方的包围是假的
SPACE_MIN = 8
SPACE_PENALTY = 60
SPACE_GATE = 14
CENTER_FLOOR = 0.25
WHITE_CLOSURE_COEF = 45    # 白方每少一个封口点 = 黑方少 45 分
WHITE_SAFE_COEF = 60       # 白方能安全填的每一格
WHITE_UNSAFE_COEF = 55     # 白方"填了会被吃"的每一格（白方在送料 → 黑方加分）
WHITE_RISK_COEF = 90       # 白方每颗挂在跳线上的子（已被 JUMP_THREAT 部分覆盖）

# ===== 计数紧迫度 =====
URGENCY_START = 10
URGENCY_MAX = 1.0
URGENCY_WHITE_WEIGHT = 90
URGENCY_SURVIVAL_WEIGHT = 900

# ===== 结构项：占山堡垒 =====
FORTRESS_RATIO = 0.85          # 堡垒成立 → ±0.85×WIN_SCORE
FORTRESS_THREAT_VALUE = 1500   # 白方预备子将尽、山还空着 → 黑方的潜在收益

# ===== 白方训练用（训练脚本读这些做特征归一化）=====
WHITE_CLOSURE_REF = 10

# ===== 扁平盘面编码（与 ds_board 一致，但不 import ds_board）=====
_FLAT_EMPTY, _FLAT_BLACK, _FLAT_WHITE = 0, 1, 2

_INDEX = {p: p.row * 5 + p.col for p in VALID_POINTS}
VALID_IDX = tuple(sorted(_INDEX.values()))

_DEG_PEN = [0] * 45
_THREAT = [()] * 45
_EDGE_W = [1000] * 45
_CAP_FROM = [[] for _ in range(45)]   # 格子 t 上的白子会被 (黑子格 a, 落点格 land) 吃

_TOP = ((0, 0), (0, 2), (0, 4), (1, 1), (1, 2), (1, 3))
_TOP_GATE = (2, 2)
_BOT = ((8, 0), (8, 2), (8, 4), (7, 1), (7, 2), (7, 3))
_BOT_GATE = (6, 2)
_MOUNTAINS = ()


def rebuild_tables():
    """（重新）构建预计算表。改了 EDGE_PENALTY / CENTER_FLOOR / JUMP_THREAT_VALUE 之后要调用。"""
    global _DEG_PEN, _THREAT, _EDGE_W, _CAP_FROM, _MOUNTAINS
    deg_pen = [0] * 45
    threat = [()] * 45
    edge_w = [1000] * 45
    cap_from = [[] for _ in range(45)]
    floor = min(1.0, max(0.0, CENTER_FLOOR))
    for p in VALID_POINTS:
        i = _INDEX[p]
        deg = len(ADJACENCY[p])
        deg_pen[i] = max(0, 6 - deg) * EDGE_PENALTY * EDGE_PENALTY_SCALE
        edge_w[i] = int(round(1000.0 * (floor + (1.0 - floor) * max(0, 6 - deg) / 4.0)))
        jumps = []
        for nb in ADJACENCY[p]:
            target = Point(nb.row + (nb.row - p.row), nb.col + (nb.col - p.col))
            if target in VALID_POINTS and target in ADJACENCY[nb]:
                jumps.append((_INDEX[nb], _INDEX[target]))
        threat[i] = tuple(jumps)
    for a in VALID_IDX:
        for mid, dest in threat[a]:
            cap_from[mid].append((a, dest))
    _DEG_PEN = deg_pen
    _THREAT = threat
    _EDGE_W = edge_w
    _CAP_FROM = cap_from
    _MOUNTAINS = ((tuple(_INDEX[Point(*c)] for c in _TOP), _INDEX[Point(*_TOP_GATE)]),
                  (tuple(_INDEX[Point(*c)] for c in _BOT), _INDEX[Point(*_BOT_GATE)]))


_NEIGHMASK = [0] * 45
for _p in VALID_POINTS:
    _i = _INDEX[_p]
    _m = 0
    for _nb in ADJACENCY[_p]:
        _m |= 1 << _INDEX[_nb]
    _NEIGHMASK[_i] = _m

_MASK4 = [0] * 45
for _i in VALID_IDX:
    _m = 1 << _i
    _frontier = _m
    for _ in range(4):
        _nxt = 0
        _f = _frontier
        while _f:
            _low = _f & -_f
            _nxt |= _NEIGHMASK[_low.bit_length() - 1]
            _f ^= _low
        _nxt &= ~_m
        _m |= _nxt
        _frontier = _nxt
    _MASK4[_i] = _m
del _p, _i, _m, _nb, _frontier, _nxt, _f, _low

# 山里"永不会被吃"的四个角格（无延伸方向 ⇒ 永远不可能成为跳吃的中转格）
_SAFE_MTN = frozenset(_INDEX[Point(*c)] for c in ((0, 0), (0, 4), (8, 0), (8, 4)))

rebuild_tables()


# ================== 基础工具 ==================

def _flatten(board):
    """返回 (45 格扁平盘面, 空格位图)。二维 Board 与 DSBoard 都能吃。"""
    grid = board.grid
    if grid and type(grid[0]) is list:
        flat = [0] * 45
        em = 0
        for p, i in _INDEX.items():
            piece = grid[p.row][p.col]
            if piece is None:
                em |= 1 << i
            else:
                flat[i] = _FLAT_BLACK if piece is Player.black else _FLAT_WHITE
        return flat, em
    em = getattr(board, 'emask', None)
    if em is None:
        em = 0
        for i in VALID_IDX:
            if grid[i] == _FLAT_EMPTY:
                em |= 1 << i
    return grid, em


def _pocket(em: int, start: int, limit: int) -> int:
    """从 start 出发、只经空格能到达的格子数；数到 limit 提前退出。"""
    seen = 1 << start
    frontier = seen
    cnt = 0
    nm = _NEIGHMASK
    while frontier:
        nxt = 0
        f = frontier
        while f:
            low = f & -f
            nxt |= nm[low.bit_length() - 1]
            f ^= low
        nxt &= em & ~seen
        if not nxt:
            return cnt
        cnt += nxt.bit_count()
        if cnt >= limit:
            return limit
        seen |= nxt
        frontier = nxt
    return cnt


def fortress_state(flat, reserve):
    """山（三角区）的"堡垒"状态：0 = 无；1 = 威胁；2 = 堡垒成立。

    成立条件是精确的：山口是黑子（唯一入口）+ 山里没有白子 + 白方预备子用尽
    ⇒ 白子永远进不了山 ⇒ 黑方的王永远有走法 ⇒ 白方赢不了（只能等 100 手判负）。
    """
    for cells, gate in _MOUNTAINS:
        if flat[gate] != _FLAT_BLACK:
            continue
        empties = 0
        blocked = False
        for i in cells:
            v = flat[i]
            if v == _FLAT_WHITE:
                blocked = True
                break
            if v == _FLAT_EMPTY:
                empties += 1
        if blocked or empties == 0:
            continue
        if reserve > 0:
            if reserve <= 3:
                return 1
            continue
        return 2
    return 0


def _scan(flat, em):
    """单遍扫描，取出所有评估都要的结构量（避免多次 45 格循环）。

    返回 dict 形式的元组：
      black_cells, white_mask, targets(位图), safe, unsafe, caps,
      white_count, deg_sum(边角惩罚), quiet(黑方安静走法数稍后另算)
    targets = 白方必须占掉的格子（黑方所有走入空格的落点 + 所有跳吃落点）
    """
    black_cells = []
    white_mask = 0
    targets = 0
    caps = 0
    white_count = 0
    deg_sum = 0
    threat = _THREAT
    nbm_all = _NEIGHMASK
    deg_pen = _DEG_PEN
    for i in VALID_IDX:
        v = flat[i]
        if v == _FLAT_WHITE:
            white_count += 1
            white_mask |= 1 << i
        elif v == _FLAT_BLACK:
            black_cells.append(i)
            deg_sum += deg_pen[i]
            nbm = nbm_all[i] & em
            if nbm:
                targets |= nbm
            for mid, dest in threat[i]:
                if flat[mid] == _FLAT_WHITE and flat[dest] == _FLAT_EMPTY:
                    caps += 1
                    targets |= 1 << dest
    safe = 0
    unsafe = 0
    cap_from = _CAP_FROM
    f = targets
    while f:
        low = f & -f
        t = low.bit_length() - 1
        f ^= low
        bad = False
        for a, land in cap_from[t]:
            if flat[a] == _FLAT_BLACK and flat[land] == _FLAT_EMPTY:
                bad = True
                break
        if bad:
            unsafe += 1
        else:
            safe += 1
    return black_cells, white_mask, targets, safe, unsafe, caps, white_count, deg_sum


def _white_mobility(flat, em, reserve):
    """白方走法数（预备子未用完时 = 空格数；用完后数盘面）。"""
    if reserve > 0:
        return em.bit_count()
    total = 0
    for i in VALID_IDX:
        if flat[i] == _FLAT_WHITE:
            total += (_NEIGHMASK[i] & em).bit_count()
    return total


def _adjacent_whites(targets, white_mask):
    """有多少个"封口点"旁边已经站着白子（能一步踏进去）。"""
    cnt = 0
    f = targets
    while f:
        low = f & -f
        t = low.bit_length() - 1
        f ^= low
        if _NEIGHMASK[t] & white_mask:
            cnt += 1
    return cnt


# ================== 主评估（黑方视角，白方计划项以负系数计入）==================

def evaluate_black_advanced(board, black_legal=None):
    """从**黑方**视角评估局面（正值 = 黑方有利 = 白方不利）。"""
    captured = board.white_captured
    if captured >= WHITE_CAPTURES_TO_WIN:
        return WIN_SCORE

    if black_legal is None:
        black_legal = board.get_legal_moves(Player.black)
    mob = len(black_legal)
    if not mob:
        return -WIN_SCORE                      # 黑方被困 → 白胜

    grid, em = _flatten(board)
    reserve = board.white_reserve

    # ---- 占山堡垒：精确判定，直接压过所有位置项 ----
    fs = fortress_state(grid, reserve)
    if fs == 2:
        return int(WIN_SCORE * FORTRESS_RATIO)

    urg = urgency(board.no_capture_plies, URGENCY_START, NO_CAPTURE_PLY_LIMIT)
    black_cells, white_mask, targets, safe, unsafe, caps, white_count, deg_sum = \
        _scan(grid, em)

    score = captured * CAPTURE_VALUE
    if CAPTURE_TAIL and captured > 4:
        k = captured / WHITE_CAPTURES_TO_WIN
        score += int(CAPTURE_TAIL * k * k * k)

    score += mob * MOBILITY_VALUE
    if mob < ESCAPE_THRESHOLD:
        score -= ESCAPE_PENALTIES[mob]
    score += urg * URGENCY_SURVIVAL_WEIGHT

    score -= deg_sum                            # 边角惩罚
    score += caps * JUMP_THREAT_VALUE           # 黑方的跳吃机会

    quiet = mob - caps
    score += quiet * QUIET_SPACE_WEIGHT         # 白方要堵的安静逃路

    # ---- 白方计划项（负系数：白方有进展 = 黑方变差）----
    need = safe + unsafe
    score -= (WHITE_CLOSURE_REF - min(need, WHITE_CLOSURE_REF)) * WHITE_CLOSURE_COEF
    score -= safe * WHITE_SAFE_COEF
    score += unsafe * WHITE_UNSAFE_COEF         # 白方要填的是危险格 → 白方在送料

    # ---- 收网进度：白方填得起就扣分，填不起就给黑方加分（替代旧的 −50000 悬崖）----
    if mob <= DEAD_MOB and caps == 0 and targets:
        demand = safe + UNSAFE_FILL_MULT * unsafe
        supply = reserve + _adjacent_whites(targets, white_mask)
        margin = supply - demand                        # >0 = 白方填得起
        if NO_CAPTURE_IS_WIN:
            plies_left = NO_CAPTURE_PLY_LIMIT - board.no_capture_plies
            time_ok = (plies_left - 2.0 * demand) / 2.0     # >0 = 白方来得及
            pressure = min(margin, time_ok)
        else:
            pressure = margin                           # 无 100 手时限：只看白方包围材料够不够
        score -= int(WIN_SCORE * DEAD_ZONE_RATIO * tanh(pressure / 2.0))
        if pressure < 0:
            score += int(WIN_SCORE * DEAD_ZONE_SAFE * tanh(-pressure / 3.0))

    if DEAD_MAP_RATIO and mob <= 2 and caps == 0:
        score -= int(WIN_SCORE * DEAD_MAP_RATIO)        # 兼容开关

    # ---- 活动空间（专治"走法不少但被挤在边角小口袋里"）----
    if SPACE_PENALTY and black_cells:
        m4 = _MASK4
        best_proxy = 0
        for i in black_cells:
            v = (m4[i] & em).bit_count() - 1
            if v > best_proxy:
                best_proxy = v
        if best_proxy < SPACE_GATE:
            space = -1
            w = 1000
            ew = _EDGE_W
            for i in black_cells:
                v = _pocket(em, i, SPACE_MIN)
                if v > space:
                    space = v
                    w = ew[i]
                elif v == space and ew[i] > w:
                    w = ew[i]
            if space < SPACE_MIN:
                score -= (SPACE_MIN - space) * SPACE_PENALTY * w // 1000

    if quiet == 0 and mob:
        score += FAKE_TRAP_WEIGHT        # 只剩吃子着法 → 白方的包围是假的

    score -= white_count * WHITE_PIECE_VALUE
    score += urg * URGENCY_WHITE_WEIGHT * mob
    if mob <= 2:
        score -= (3 - mob) * (200 + urg * 600)

    if fs == 1:
        score += FORTRESS_THREAT_VALUE   # 白方预备子将尽、山还空着
    return score


def evaluate_white_advanced(board, white_legal=None, black_legal=None):
    """从**白方**视角评估局面 = 黑方视角取负（零和，保证 negamax 不振荡）。

    保留这个函数名有两个用处：
      1. 外部脚本/测试可以直接问"白方怎么看这个局面"；
      2. 将来若要做非零和（例如"最大化对手失误率"），把这里换成独立的模型，
         同时必须把 ai_advanced 的叶值传播改成"双值"（见 README 的说明），
         否则会出现奇偶层振荡。
    """
    return -evaluate_black_advanced(board, black_legal)


def evaluate_side_to_move(board, black_legal=None):
    """按行棋方返回**行棋方视角**的分值（negamax 的叶值统一走这里）。"""
    cur = getattr(board, 'current', None)
    if cur is not None:
        black_to_move = (cur == _FLAT_BLACK)
    else:
        black_to_move = (board.current_player is Player.black)
    if black_to_move:
        return evaluate_black_advanced(board, black_legal)
    return -evaluate_black_advanced(board, black_legal)


# ================== 白方的静态排序（搜索层用，不受零和约束）==================

def white_order_keys(board, legal):
    """白方候选走法的静态排序分（只在根节点用）：越大越先试。

    白方唯一目标是"让黑方无子可动"，所以排序不看中心度，而看：
      · 能不能直接占掉黑方的封口点；
      · 能不能靠近封口点（下一手可填）；
      · 落点会不会立刻被跳吃（那是在给黑方送料）；
      · 山里落子优先选四个永远吃不掉的角格。
    """
    flat, em = _flatten(board)
    _bc, _wm, targets, _safe, _unsafe, _caps, _wc, _ds = _scan(flat, em)
    cap_from = _CAP_FROM
    keys = {}
    for code in legal:
        if code < 0:
            i = -code - 1
            k = 30
            if (targets >> i) & 1:
                k += 120
            k += 14 * (_NEIGHMASK[i] & targets).bit_count()
            bad = False
            for a, land in cap_from[i]:
                if flat[a] == _FLAT_BLACK and flat[land] == _FLAT_EMPTY:
                    bad = True
                    break
            k += -90 if bad else 25
            if i in _SAFE_MTN:
                k += 60
            keys[code] = k
        else:
            d = code % 45
            k = 14 * (_NEIGHMASK[d] & targets).bit_count()
            if (targets >> d) & 1:
                k += 40
            keys[code] = k
    return keys

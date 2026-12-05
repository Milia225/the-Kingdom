# mcts_eval.py
# 蒙特卡洛树搜索（MCTS）**专用**叶子估值：黑方视角打分（正值 = 黑方有利）。
#
# 本文件是 MCTS 权重的**唯一定义处**。深度搜索的评估在 ds_eval.py，两份权重互不相干：
# 改这里的任何常数，高级 AI（negamax）的输出不会有任何变化（反之亦然）。
# 这也是本次"解绑"的核心：以前两者共用一个 _score_common(steep_block=...)，
# 公共项（吃子/机动性/边缘/威胁/紧迫度）一改两边一起变。
#
# 评估语义与拆分前 ai_eval 的「steep 口径」逐位一致（只做解绑，没有改公式）。
#
# ============================================================================
# 本轮新增（只影响 MCTS 的叶子估值）：
#
#   1) 逐王逃逸区：对每个黑王做一次可达性洪泛（BFS），得到它"还能游走的空间"大小；
#   2) 逐王进度 = 1 - 逃逸区 / ESCAPE_REF，按 **blend 聚合**
#      （PROGRESS_BLEND_MAX·最紧的王 + 其余给两个王的平均）：
#        - 旧口径只看最松的王（min）：因为进度对逃逸区线性递减，
#          min(1-r/REF) ≡ 1-max(r)/REF，也就是**封死一个王不加分**；
#          离线实测 91.3% 的局面该项恒为 0、87.2% 的局面里所有候选走法同分。
#        - 只看最紧的王（max）能补上“先收掉一个”的方向，但封死一个王之后
#          对第二个王失去梯度（会出现第二个平台）。
#        - blend 两者兼顾：PROGRESS_BLEND_MAX=1.0 即纯 max，0.0 即纯 mean。
#   2b) 双尺度：同一份逃逸区同时喂给两把尺子——
#        细尺度 ESCAPE_REF=10（权重 1200）：守终局那几手的尖锐度，
#          逃逸区每压 1 格值 180~228 分；但逃逸区 ≥ 10 时恒为 0。
#        粗尺度 ESCAPE_REF_WIDE=26（权重 400）：守中局覆盖面。
#          真实局面每王逃逸区中位数是 18，而细尺子单独用时
#          “中局对候选走法完全同分”的比例高达 75%（离线实测）。
#   3) 资源维度：把两个王"必须堵住的点"取并集得到所需最小覆盖点数，
#      白方棋子不够覆盖（white_resource 口径）时直接判黑方必胜。
#   4) 回合资源界：白方的"倒计时钟" = (NO_CAPTURE_PLY_LIMIT - no_capture_plies) / 2。
#      白方每回合最多把 need 里的 1 个点变成白子，所以 need / 剩余回合数 就是
#      "白方的时间紧迫度"：≥1 表示按当前速度来不及（判黑方必胜，剪枝），
#      小于 1 则作为连续紧迫度加到黑方分数上——白方走"不减少 need"的棋会一直
#      背着这个紧迫度，这就是把它"告知白方"的方式。
#
# 为什么用 min 而不是 sum：白方的胜利条件是"黑方合法走法 = 0"，只要还有一个王能走，
# 白方就没有赢。旧口径把所有王的封锁压力**求和**，会让"两个王各封一半"看起来和
# "彻底封死一个"一样好，模型无法分辨该先解决哪一边；min 直接对齐胜利条件。
#
# 性能：逃逸区用「点编号 + 位掩码」实现（不走 Point 集合、不做哈希），
# 并且有两条短路：王的即时走法数 ≥ ESCAPE_REF（逃逸区必然也 ≥）直接返回 0，
# 洪泛点数达到 ESCAPE_REF+1 也立即停。实测叶子估值的额外开销 ≈ 3~4 µs。
# ============================================================================

from gotypes import Player, Point
from goboard_slow import VALID_POINTS, ADJACENCY, WHITE_CAPTURES_TO_WIN, NO_CAPTURE_PLY_LIMIT
from features import urgency

WIN_SCORE = 100000

# ===== MCTS 专用权重（与 ds_eval 各自独立，允许不同取值）=====
CAPTURE_VALUE = 400        # 每吃一颗白子
MOBILITY_VALUE = 8         # 黑方每个合法走法
KING_MOB_NORM = 8.0        # 单个黑王的"参考机动性"（开局实测每个王 8 个走法）
BLOCK_PRESSURE = 40.0      # 单个黑王机动性趋近 0 时的陡增权重
EDGE_PENALTY = 10          # 黑子连线少（角落/边缘）时每缺一条连线
JUMP_THREAT_VALUE = 80     # 一个可跳吃机会
WHITE_PIECE_VALUE = 2      # 盘上每颗白子（包围材料）

# ===== 计数紧迫度（MCTS 自己一份）=====
URGENCY_START = 40
URGENCY_MAX = 1.0
URGENCY_WHITE_WEIGHT = 90
URGENCY_SURVIVAL_WEIGHT = 900

# ===== 新增：逐王逃逸区 / 进度（双尺度，blend 聚合）=====
ESCAPE_REF = 10.0              # 细尺度量程：守终局的尖锐度（逃逸区 ≥ 此值 → 进度为 0）
PROGRESS_FINE_WEIGHT = 1200.0  # 细尺度权重（数值 = 原来的 PROGRESS_MIN_WEIGHT，未改）
ESCAPE_REF_WIDE = 26.0         # 粗尺度量程：守中局的覆盖面（逃逸区中位数 ≈ 18）
PROGRESS_COARSE_WEIGHT = 400.0 # 粗尺度权重
PROGRESS_BLEND_MAX = 0.6       # 两档共用聚合系数：0.6·最紧的王 + 0.4·两个王的平均
                               #   1.0 = 纯 max，0.0 = 纯 mean（旧的 min 已弃用）
PROGRESS_SQUARE = True         # 两档都做平方整形：越接近封死，斜率越大

# ===== 新增：资源维度（剪枝）=====
RESOURCE_CHECK = True          # 白方棋子不够覆盖 → 直接判黑方必胜
RESOURCE_RESERVE_ONLY = False  # True = 只用"预备白子"计数（实验口径，见 white_resource）
                               # False = "盘上白子 + 预备白子"（默认，稳态口径）

# ===== 新增：回合资源界（白方的倒计时钟）=====
TURN_BOUND_ENABLED = True      # 硬界：白方来不及封死 → 直接判黑方必胜（剪枝）
TURN_PRESSURE_WEIGHT = 600.0   # 软界：紧迫度 ∈ [0,1] 的权重（黑方加分）
TURN_PRUNE_MARGIN = 0.5        # 硬界留的余量：need 要超过剩余回合数 0.5 手才判死
TURN_GATE_TURNS = 20.0         # 只有剩余回合数低于此值（ncp ≥ 60）才启用本项，
                               # 避免在时间宽裕的开中局白花计算


# ============================================================================
# 快速表示：点编号 + 位掩码
# ============================================================================
_POINTS = tuple(sorted(VALID_POINTS))                 # 按 (row, col) 稳定排序
_IDX = {p: i for i, p in enumerate(_POINTS)}
_MAX_DEG = max(len(ADJACENCY[p]) for p in _POINTS)     # 单点最大邻居数（本盘为 8）


def _build_trans():
    """每个点的转移表 [(邻居编号, 跳吃落点编号或 -1), ...]。

    跳吃几何与 goboard_slow.get_legal_moves 里黑方跳吃那一段**逐位一致**：
    落点 = 被跳点 + (被跳点 - 起点)，且落点必须与被跳点相邻。
    """
    trans = []
    for p in _POINTS:
        row = []
        for nb in ADJACENCY[p]:
            land = Point(2 * nb.row - p.row, 2 * nb.col - p.col)
            if land in VALID_POINTS and land in ADJACENCY[nb]:
                row.append((_IDX[nb], _IDX[land]))
            else:
                row.append((_IDX[nb], -1))
        trans.append(tuple(row))
    return tuple(trans)


_TRANS = _build_trans()


def _board_masks(board):
    """(白子掩码, 黑子掩码)。供本文件的公开辅助函数使用（热路径里复用主循环的结果）。"""
    white = black = 0
    for i, p in enumerate(_POINTS):
        piece = board.get(p)
        if piece is Player.white:
            white |= 1 << i
        elif piece is Player.black:
            black |= 1 << i
    return white, black


def _escapes_mask(idx, white_mask, occ_mask):
    """该王"一步就能走到的空点"掩码 = 走一格 + 跳吃落点。开销 O(邻居数)。"""
    out = 0
    for nb, land in _TRANS[idx]:
        nbit = 1 << nb
        if white_mask & nbit:            # 邻居是白子 → 只能考虑跳吃
            if land < 0:
                continue
            lbit = 1 << land
            if not (occ_mask & lbit):
                out |= lbit
        elif not (occ_mask & nbit):      # 邻居是空点 → 可以走一格
            out |= nbit
    return out


def _escape_count_capped(idx, white_mask, occ_mask, cap):
    """从 idx 出发的可达闭包大小（**含 idx 自身**）；点数一达到 cap 就立刻返回 cap。

    cap 的用途：我们只关心"逃逸区是否 ≥ ESCAPE_REF"，一旦数到就没必要继续洪泛。

    近似说明（有意为之）：
      白子当永久障碍——真实规则里跳吃会把那颗白子拿走、空间更大，所以这里的
      逃逸区略偏小（进度偏乐观）。它只是一个整形项，不需要严格值。
    """
    seen = 1 << idx
    count = 1
    frontier = seen
    while frontier:
        low = frontier & -frontier
        p = low.bit_length() - 1
        frontier ^= low
        for nb, land in _TRANS[p]:
            nbit = 1 << nb
            if white_mask & nbit:
                # 邻居是白子：只能吞后落在其后的空点（落点必须为空）
                if land < 0:
                    continue
                bit = 1 << land
                if occ_mask & bit:
                    continue
            elif occ_mask & nbit:
                continue
            else:
                bit = nbit
            if seen & bit:
                continue
            seen |= bit
            count += 1
            if count >= cap:
                return cap
            frontier |= bit
    return count


def _escape_size(idx, mobility, white_mask, occ_mask, cap):
    """逃逸区大小（不含王自身占的那个点）。

    cap 的含义：数到 cap 个点就停，返回值 cap-1 表示“至少 cap-1”
    （已超出量程，各尺度下进度都是 0，不需要确切值）。
    """
    if mobility >= cap:                     # 即时走法数已超量程，不必洪泛
        return cap - 1
    return _escape_count_capped(idx, white_mask, occ_mask, cap) - 1


def _progress_from_size(size, ref):
    """逃逸区大小 → 该尺度下的进度 ∈ [0,1]（1 = 已封死）。"""
    if size >= ref:
        return 0.0
    return 1.0 - size / ref


def _king_progress(idx, mobility, white_mask, occ_mask):
    """单个黑王的封锁进度 ∈ [0,1]（细尺度口径）。"""
    cap = int(ESCAPE_REF) + 1
    return _progress_from_size(
        _escape_size(idx, mobility, white_mask, occ_mask, cap), ESCAPE_REF)


# ---------------------------------------------------------------------------
# 公开辅助函数（Point 口径，供调试脚本 / 复盘工具使用；热路径不调用它们）
# ---------------------------------------------------------------------------

def immediate_escapes(board, king: Point):
    """黑王 king 这一步就能走到的空点集合（走一格 + 跳吃落点）。"""
    white, black = _board_masks(board)
    mask = _escapes_mask(_IDX[king], white, white | black)
    return {_POINTS[i] for i in range(len(_POINTS)) if (mask >> i) & 1}


def escape_region_size(board, king: Point) -> int:
    """黑王 king 的静态可达逃逸区大小（不含王自身占的点）。"""
    white, black = _board_masks(board)
    return _escape_count_capped(_IDX[king], white, white | black, 1 << 30) - 1


def king_progress(board, king: Point, mobility: int) -> float:
    """单个黑王的封锁进度 ∈ [0,1]（Point 口径的公开版本）。"""
    white, black = _board_masks(board)
    return _king_progress(_IDX[king], mobility, white, white | black)


def min_cover_needed(board, kings) -> int:
    """把**所有**黑王同时封死，至少还需要白方占住的**不同空点数**。

    每个王的 immediate_escapes 取并集（两个王共用的落点只算一次）。
    这些点最终必须全被白子占住，否则对应那个王仍然有路可走。
    """
    white, black = _board_masks(board)
    occ = white | black
    need = 0
    for king in kings:
        need |= _escapes_mask(_IDX[king], white, occ)
    return need.bit_count()


def white_resource(board, white_count: int) -> int:
    """白方可支配的棋子数。

    两个口径：
      RESOURCE_RESERVE_ONLY = True  → 只算预备白子 board.white_reserve；
      RESOURCE_RESERVE_ONLY = False → 预备白子 + 盘上白子（默认）。

    为什么默认不是"只算预备子"：15 颗预备子落完后 white_reserve 恒为 0，
    而所需覆盖点数几乎总是 ≥ 1，于是"reserve < need"在任何中残局都成立，
    会把几乎全部叶子判成黑方必胜 —— 叶子值退化成常数，白方的搜索失去全部梯度。
    盘上白子虽然不能凭空增加，但落子阶段结束后白方每回合都能挪动一颗，
    它仍然是可支配资源，计入总量才是稳定口径。
    """
    if RESOURCE_RESERVE_ONLY:
        return board.white_reserve
    return white_count + board.white_reserve


def white_turns_left(board) -> float:
    """白方在“连续 100 手无吃子判黑胜”之前，最多还能走多少手。

    每 2 个 ply 里白方走 1 手（黑方吃子会清零 no_capture_plies，计时重新开始）。
    用浮点保留“半回合”，好让紧迫度在最后一手附近仍然连续变化。
    """
    remain = NO_CAPTURE_PLY_LIMIT - board.no_capture_plies
    if remain <= 0:
        return 0.0
    return remain / 2.0


def turn_pressure(need: int, turns_left: float) -> float:
    """白方的时间紧迫度 ∈ [0,1]：need / 剩余回合数。

    = 1 表示“白方就算每手都封一个点，也刚好（来不及）把黑方堵死”。
    白方每回合只能把 need 里的 1 个点变成白子，所以这个比值就是它的进度表。
    """
    if turns_left <= 0:
        return 1.0
    ratio = need / turns_left
    return 1.0 if ratio > 1.0 else ratio


def evaluate_black_mcts(board, black_legal=None):
    """从黑方视角评估局面（正值 = 黑方有利）——MCTS 叶子估值专用口径。

    按**每个黑王**分别计算机动性，且越接近 0 惩罚越陡（只封住一个不算进度）。
    此项对比重敏感，与"别被吃"存在张力，所以只给 MCTS 用。
    """
    if board.white_captured >= WHITE_CAPTURES_TO_WIN:
        return WIN_SCORE

    if black_legal is None:
        black_legal = board.get_legal_moves(Player.black)
    if not black_legal:
        return -WIN_SCORE  # 黑方被困 → 白胜

    urg = urgency(board.no_capture_plies, URGENCY_START, NO_CAPTURE_PLY_LIMIT)
    score = board.white_captured * CAPTURE_VALUE

    mob = len(black_legal)
    score += mob * MOBILITY_VALUE

    # 无吃子倒计时越接近 100，黑方"能拖多久"本身就越值钱
    score += urg * URGENCY_SURVIVAL_WEIGHT

    # 每个黑王各自的机动性（按走法的起点分组，用点编号做键）
    king_mob = {}
    for mv in black_legal:
        if not mv.is_placement:
            k = _IDX[mv.start]
            king_mob[k] = king_mob.get(k, 0) + 1

    white_mask = 0
    black_mask = 0
    king_idx = []
    for i, p in enumerate(_POINTS):
        piece = board.get(p)
        if piece is Player.white:
            white_mask |= 1 << i
        elif piece is Player.black:
            black_mask |= 1 << i
            king_idx.append(i)
            # 封堵压力：该王机动性越接近 0，惩罚越陡（平方倒数）
            m = king_mob.get(i, 0)
            score -= BLOCK_PRESSURE * (KING_MOB_NORM / max(m, 1)) ** 2
            deg = len(ADJACENCY[p])
            score -= max(0, 6 - deg) * EDGE_PENALTY
            for nb in ADJACENCY[p]:
                if board.get(nb) is Player.white:
                    dr = nb.row - p.row
                    dc = nb.col - p.col
                    target = Point(nb.row + dr, nb.col + dc)
                    if target in VALID_POINTS and board.get(target) is None:
                        if target in ADJACENCY[nb]:
                            score += JUMP_THREAT_VALUE

    white_count = white_mask.bit_count()
    occ_mask = white_mask | black_mask

    # ===== 逐王逃逸区 → 进度（双尺度 × blend 聚合）=====
    # 一次洪泛拿到逃逸区大小，同时喂给细/粗两把尺子；
    # 每档都按 blend 聚合（0.6·最紧的王 + 0.4·两个王的平均）。
    cap = int(ESCAPE_REF_WIDE) + 1
    fine_max = fine_sum = 0.0
    coarse_max = coarse_sum = 0.0
    for i in king_idx:
        size = _escape_size(i, king_mob.get(i, 0), white_mask, occ_mask, cap)
        pf = _progress_from_size(size, ESCAPE_REF)
        pc = _progress_from_size(size, ESCAPE_REF_WIDE)
        fine_sum += pf
        coarse_sum += pc
        if pf > fine_max:
            fine_max = pf
        if pc > coarse_max:
            coarse_max = pc
    n_kings = len(king_idx) if king_idx else 1
    fine_agg = (PROGRESS_BLEND_MAX * fine_max
                + (1.0 - PROGRESS_BLEND_MAX) * fine_sum / n_kings)
    coarse_agg = (PROGRESS_BLEND_MAX * coarse_max
                  + (1.0 - PROGRESS_BLEND_MAX) * coarse_sum / n_kings)

    # ===== 资源维度（棋子 / 回合）：所需最小覆盖点数只算一次 =====
    # 两个门限任一命中才去算 need：
    #   棋子门限：白方资源 < 单王最大邻居数 × 王数（need 的上界），否则不可能不够；
    #   回合门限：剩余白方回合 < TURN_GATE_TURNS（时间开始紧了）。
    resource = white_resource(board, white_count)
    turns_left = white_turns_left(board)
    need = -1
    if ((RESOURCE_CHECK and resource < _MAX_DEG * len(king_idx))
            or (TURN_BOUND_ENABLED and turns_left < TURN_GATE_TURNS)):
        mask = 0
        for i in king_idx:
            mask |= _escapes_mask(i, white_mask, occ_mask)
        need = mask.bit_count()

    # 棋子资源：白方占不住这些点 → 永远困不死黑方 → 黑方必胜
    if need >= 0 and RESOURCE_CHECK and need > resource:
        # 这是可证明的方向，直接给必胜分：搜索到这里不必再往下算。
        return WIN_SCORE

    # 回合资源：白方每回合最多把 need 里的 1 个点变成白子，来不及就是来不及
    # 时序门限：紧迫度是“时钟”信号，不能因为“棋子不足”这个门限算出了 need 就跟着计入。
    if need >= 0 and TURN_BOUND_ENABLED and turns_left < TURN_GATE_TURNS:
        if need > turns_left + TURN_PRUNE_MARGIN:
            # 比“每手都封一个点”还差得多 → 黑方拖到 100 手无吃子必胜，剪掉
            return WIN_SCORE
        # 软界：紧迫度直接加在黑方分数上。白方走“不减少 need”的棋会一直背着它，
        # 走“能减少 need”的棋才会降低它——这就是把“时间有多紧”告知白方的方式。
        score += TURN_PRESSURE_WEIGHT * turn_pressure(need, turns_left)

    if PROGRESS_SQUARE:
        score += PROGRESS_FINE_WEIGHT * fine_agg * fine_agg
        score += PROGRESS_COARSE_WEIGHT * coarse_agg * coarse_agg
    else:
        score += PROGRESS_FINE_WEIGHT * fine_agg
        score += PROGRESS_COARSE_WEIGHT * coarse_agg

    score -= white_count * WHITE_PIECE_VALUE
    score += urg * URGENCY_WHITE_WEIGHT * mob
    return score

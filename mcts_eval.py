# mcts_eval.py
# 蒙特卡洛树搜索（MCTS）**专用**叶子估值：黑方视角打分（正值 = 黑方有利）。
#
# 本文件是 MCTS 权重的**唯一定义处**。深度搜索的评估在 ds_eval.py，两份权重互不相干：
# 改这里的任何常数，高级 AI（negamax）的输出不会有任何变化（反之亦然）。
# 这也是本次"解绑"的核心：以前两者共用一个 _score_common(steep_block=...)，
# 公共项（吃子/机动性/边缘/威胁/紧迫度）一改两边一起变。
#
# 评估语义与拆分前 ai_eval 的「steep 口径」逐位一致（只做解绑，没有改公式）。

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

    # 每个黑王各自的机动性（按走法的起点分组）
    king_mob = {}
    for mv in black_legal:
        if not mv.is_placement:
            king_mob[mv.start] = king_mob.get(mv.start, 0) + 1

    white_count = 0
    for p in VALID_POINTS:
        piece = board.get(p)
        if piece == Player.white:
            white_count += 1
        elif piece == Player.black:
            # 封堵压力：该王机动性越接近 0，惩罚越陡（平方倒数）
            m = king_mob.get(p, 0)
            score -= BLOCK_PRESSURE * (KING_MOB_NORM / max(m, 1)) ** 2
            deg = len(ADJACENCY[p])
            score -= max(0, 6 - deg) * EDGE_PENALTY
            for nb in ADJACENCY[p]:
                if board.get(nb) == Player.white:
                    dr = nb.row - p.row
                    dc = nb.col - p.col
                    target = Point(nb.row + dr, nb.col + dc)
                    if target in VALID_POINTS and board.get(target) is None:
                        if target in ADJACENCY[nb]:
                            score += JUMP_THREAT_VALUE

    score -= white_count * WHITE_PIECE_VALUE
    score += urg * URGENCY_WHITE_WEIGHT * mob
    return score

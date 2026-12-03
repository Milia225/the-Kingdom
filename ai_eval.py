# ai_eval.py
# 局面评估：黑方视角打分（正值 = 黑方有利）。
#
# 本文件对**外部**只暴露两个互不相干的入口：
#   evaluate_black_advanced(board, black_legal=None)  ← ai_advanced 的 negamax 叶子
#   evaluate_black_mcts(board, black_legal=None)      ← ai_mcts 的叶子估值
# 两者的差别只在内部的 steep_block 口径；该口径是本文件的私有实现细节，
# 不对调用方暴露关键字参数。想改 MCTS 的评估项，只能动 evaluate_black_mcts 那一侧，
# 高级 AI 的棋力在结构上因此不受影响。

from gotypes import Player, Point
from goboard_slow import VALID_POINTS, ADJACENCY, WHITE_CAPTURES_TO_WIN
# URGENCY_START / URGENCY_MAX 的唯一定义在 ai_common（跟着 _urgency 走），这里转发
from ai_common import _urgency, URGENCY_START, URGENCY_MAX  # noqa: F401

WIN_SCORE = 100000

# ===== 评估函数权重（从黑方视角，正值对黑方有利）=====
CAPTURE_VALUE = 400        # 每吃一颗白子（黑方的首要目标）
MOBILITY_VALUE = 8         # 黑方每个合法走法
KING_MOB_NORM = 8.0        # 单个黑王的“参考机动性”（开局实测每个王 8 个走法）
BLOCK_PRESSURE = 40.0      # 单个黑王机动性趋近 0 时的陡增权重：-BLOCK_PRESSURE*(NORM/m)^2
ESCAPE_THRESHOLD = 3       # （旧版口径）黑方合法走法少于该值才算真正危险
ESCAPE_PENALTY = 500       # （旧版口径）真正危险时每少一个走法的惩罚
EDGE_PENALTY = 10          # 黑子连线少（角落/边缘）时每缺一条连线
JUMP_THREAT_VALUE = 80     # 一个可跳吃机会
WHITE_PIECE_VALUE = 2      # 盘上每颗白子（包围材料）

# ===== 计数紧迫度 =====
URGENCY_WHITE_WEIGHT = 90  # 满紧迫度时，黑方每多一个走法对白方的额外不利
URGENCY_SURVIVAL_WEIGHT = 900  # 满紧迫度时，逼近 100 手对黑方的额外价值，
                               # 使白方宁弃子也要在计时前收网


def evaluate_black_advanced(board, black_legal=None):
    """从黑方视角评估局面（正值 = 黑方有利）——**高级 AI / negamax 专用口径**。

    保持原有口径：机动性只在总量 < ESCAPE_THRESHOLD 时才重罚，
    适合“浅层精算 + 剪枝”。MCTS 的 steep_block 口径**不会**影响这里。

    - 黑方活动范围越小惩罚越重：黑方优先逃脱，白方乐于收紧包围。
    - 黑子连线越少（角落/边缘）惩罚越大：鼓励白方把黑方逼入角落。
    - 计数紧迫度：越接近 100 手，走法数量的权重越高，
      白方压缩走法的收益、黑方保住走法的收益都被放大。
    """
    return _score_common(board, black_legal, False)


def evaluate_black_mcts(board, black_legal=None):
    """从黑方视角评估局面（正值 = 黑方有利）——**MCTS 叶子估值专用口径**。

    按**每个黑王**分别计算机动性，且越接近 0 惩罚越陡（只封住一个不算进度）。
    此项对比重敏感，与“别被吃”存在张力，所以只给 MCTS 用。
    高级 AI 不使用本函数，改动这里不会影响高级 AI。
    """
    return _score_common(board, black_legal, True)


def _score_common(board, black_legal, steep_block):
    """两个口径的公共实现；steep_block 是本文件私有的口径开关，不对外暴露。"""
    if board.white_captured >= WHITE_CAPTURES_TO_WIN:
        return WIN_SCORE

    if black_legal is None:
        black_legal = board.get_legal_moves(Player.black)
    if not black_legal:
        return -WIN_SCORE  # 黑方被困 → 白胜

    urgency = _urgency(board)
    score = board.white_captured * CAPTURE_VALUE

    mob = len(black_legal)
    score += mob * MOBILITY_VALUE
    if not steep_block and mob < ESCAPE_THRESHOLD:
        # 旧版口径：真正逼近被围困时才重罚，平时不要过度防守
        score -= (ESCAPE_THRESHOLD - mob) * ESCAPE_PENALTY

    # 无吃子倒计时越接近 100，黑方"能拖多久"本身就越值钱
    score += urgency * URGENCY_SURVIVAL_WEIGHT

    # 每个黑王各自的机动性（按走法的起点分组），仅 steep_block 口径用
    king_mob = {}
    if steep_block:
        for mv in black_legal:
            if not mv.is_placement:
                king_mob[mv.start] = king_mob.get(mv.start, 0) + 1

    white_count = 0
    for p in VALID_POINTS:
        piece = board.get(p)
        if piece == Player.white:
            white_count += 1
        elif piece == Player.black:
            if steep_block:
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
    # 紧迫时，白方每多留给黑方一个走法都要额外付出代价
    score += urgency * URGENCY_WHITE_WEIGHT * mob
    if not steep_block and mob <= 2:
        # 旧版口径：收网信号（黑方只剩极少走法时白方应尽快堵死）
        score -= (3 - mob) * (200 + urgency * 600)
    return score

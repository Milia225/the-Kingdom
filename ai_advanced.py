# ai_advanced.py
# 高级 AI：迭代加深 + Negamax + Alpha-Beta + 置换表（时间驱动）。
#
# 依赖边界（结构上的解耦保证）：
#   只允许 import ai_common / ai_eval / goboard_slow / gotypes。
#   **禁止**引用 ai_mcts / ai_mcts_heuristics —— 改 MCTS 不可能碰到这里的棋力。

import random
import time

from gotypes import Player
from goboard_slow import ADJACENCY
from ai_common import INF, _fast_clone, _is_capture_move, _pos_key
from ai_eval import WIN_SCORE, evaluate_black_advanced

# ===== 重复局面惩罚（只罚白方，黑方乐意重复）=====
REPETITION_PENALTY = 6000

# ===== 搜索参数 =====
SEARCH_TIME_LIMIT = 4.0    # 高级 AI 每步思考时间（秒）
SEARCH_MAX_DEPTH = 12


class _Timeout(Exception):
    pass


def advanced_select_move(board, player: Player,
                         time_limit=SEARCH_TIME_LIMIT):
    legal = board.get_legal_moves(player)
    if not legal:
        return None
    if len(legal) == 1:
        return legal[0]

    deadline = time.time() + time_limit
    table = {}
    repeats = {}
    best_move = legal[0]
    last_scores = None

    for depth in range(2, SEARCH_MAX_DEPTH + 1):
        try:
            move, scores = _search_root(board, player, depth, deadline,
                                        table, repeats)
        except _Timeout:
            break
        best_move = move
        last_scores = scores
        if time.time() > deadline - time_limit * 0.6:
            break

    # 若最后一次完整迭代发现所有走法都平庸，随机化以免形成死循环
    if last_scores:
        top = max(last_scores.values())
        if top <= 0 and len(last_scores) > 1:
            best_move = random.choice(
                [m for m, s in last_scores.items() if s >= top - 1e-6])
    return best_move


def advanced_select_move_depth(board, player: Player, depth=3):
    """固定深度搜索（不按时间截断）。

    专供棋力评估的“固定尺子”使用：同样的局面 + 同样的深度，
    永远得到同样的走法，不会因为机器快慢或后台负载而抖动。
    """
    legal = board.get_legal_moves(player)
    if not legal:
        return None
    if len(legal) == 1:
        return legal[0]
    move, _ = _search_root(board, player, max(1, int(depth)),
                           float('inf'), {}, {})
    return move


def _search_root(board, player, depth, deadline, table, repeats):
    legal = board.get_legal_moves(player)
    ordered = _order_moves(board, legal, player)
    scores = {}
    best_move = ordered[0]
    alpha = -INF
    visited = set()

    for move in ordered:
        if time.time() > deadline:
            raise _Timeout
        child = _fast_clone(board)
        child.do_move(move)

        penalty = 0.0
        if player == Player.white:
            key = child.position_key()
            # 本局真实出现过的局面 + 本次搜索内已试过的走法
            seen = board.repeat_count(key) + (1 if key in visited else 0)
            if seen:
                penalty = REPETITION_PENALTY
            visited.add(key)

        # 白方视角：重复局面要扣分
        val = -_negamax(child, depth - 1, -INF, -alpha, deadline, table) - penalty
        scores[move] = val
        if val > alpha:
            alpha = val
            best_move = move
    return best_move, scores


def _negamax(board, depth, alpha, beta, deadline, table):
    if time.time() > deadline:
        raise _Timeout

    current = board.current_player
    legal = board.get_legal_moves(current)

    over, winner = board.is_game_over(legal, check_clock=False)
    if over:
        if winner is None:
            return 0.0
        # 按剩余深度加权：越早达成胜利分数越高，避免 AI 拖延
        win = WIN_SCORE + depth * 1000
        return win if winner == current else -win

    if depth <= 0:
        if current == Player.black:
            return evaluate_black_advanced(board, legal)
        return -evaluate_black_advanced(board)

    key = _pos_key(board)
    cached = table.get(key)
    if cached is not None and cached[0] >= depth:
        flag, val = cached[1], cached[2]
        if flag == 0:
            return val
        if flag == 1 and val <= alpha:
            return alpha
        if flag == 2 and val >= beta:
            return beta

    best = -INF
    for move in _order_moves(board, legal, current):
        child = _fast_clone(board)
        child.do_move(move)

        val = -_negamax(child, depth - 1, -beta, -alpha, deadline, table)
        if val > best:
            best = val
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break

    if best <= alpha:
        table[key] = (depth, 1, best)
    elif best >= beta:
        table[key] = (depth, 2, best)
    else:
        table[key] = (depth, 0, best)
    return best


def _order_moves(board, moves, player: Player):
    scored = []
    for move in moves:
        priority = 0
        if player == Player.black and not move.is_placement:
            if _is_capture_move(board, move):
                priority = 1000
        elif player == Player.white and move.is_placement:
            priority = sum(1 for nb in ADJACENCY[move.place]
                           if board.get(nb) == Player.black)
        scored.append((-priority, move))
    scored.sort(key=lambda x: x[0])
    return [m for _, m in scored]

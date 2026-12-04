# ai_beginner.py
# 初级 AI：启发式打分 + 从前 3 名里随机取一手（带随机项，弱而活泼）。
# 只依赖 ai_common / gotypes / goboard_slow。

import random

from gotypes import Player
from goboard_slow import ADJACENCY
from ai_common import _fast_clone
from features import is_white_capturable


def beginner_select_move(board, player: Player):
    candidates = board.get_legal_moves(player)
    if not candidates:
        return None
    scored = [(beginner_score(board, move, player), move) for move in candidates]
    scored.sort(key=lambda x: -x[0])
    top_k = min(3, len(scored))
    return random.choice([m for _, m in scored[:top_k]])


def beginner_score(board, move, player: Player):
    next_board = _fast_clone(board)
    captured_before = next_board.white_captured
    next_board.do_move(move)
    black_mob = len(next_board.get_legal_moves(Player.black))
    dest = move.place if move.is_placement else move.end

    score = 0.0
    if black_mob == 0:
        score += 1000 if player == Player.white else -1000

    if player == Player.black:
        score += (next_board.white_captured - captured_before) * 100
        score += black_mob * 4
    else:
        score -= black_mob * 4
        score += sum(1 for nb in ADJACENCY[dest]
                     if next_board.get(nb) == Player.black) * 2
        if not move.is_placement and is_white_capturable(next_board, dest):
            score -= 20

    score -= abs(dest.row - 4) * 0.3 + abs(dest.col - 2) * 0.3
    score += random.random() * 3
    return score

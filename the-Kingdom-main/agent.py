# agent.py
# 机器决策模块：beginner（初级）/ advanced（高级）/ mcts（蒙特卡洛）。
#
# 胜负规则（与 goboard_slow.py 一致）：
#   - 白胜：黑方无任何合法走法。
#   - 黑胜：黑方吃掉 11 颗白子；或连续 100 手黑方无吃子且黑方仍可走子。
#
# 高级 AI 的三项关键改进：
#   1. 计数紧迫度：no_capture_plies 越接近 100，白方压缩黑方走法的收益越大，
#      黑方保住走法的收益也越大。这样白方会"意识到再不收网就输了"。
#   2. 重复局面惩罚：白方重复走过同一局面（来回交换）会被扣分，逼它换方案。
#   3. 更深的搜索：迭代加深 + Alpha-Beta + 置换表，限时放宽到 4 秒。

import math
import random
import time

from gotypes import Player, Point, Move
from goboard_slow import (Board, VALID_POINTS, ADJACENCY,
                          WHITE_CAPTURES_TO_WIN, NO_CAPTURE_PLY_LIMIT)

# 跳吃的几种位移模式
_JUMP_PATTERNS = [(2, 0), (0, 2), (2, 2), (0, 4)]
_JUMP_PATTERN_SET = set(_JUMP_PATTERNS)

INF = float('inf')
WIN_SCORE = 100000

# ===== 评估函数权重（从黑方视角，正值对黑方有利）=====
CAPTURE_VALUE = 400        # 每吃一颗白子（黑方的首要目标）
MOBILITY_VALUE = 8         # 黑方每个合法走法
ESCAPE_THRESHOLD = 3       # 黑方合法走法少于该值才算真正危险
ESCAPE_PENALTY = 500       # 真正危险时每少一个走法的惩罚
EDGE_PENALTY = 10          # 黑子连线少（角落/边缘）时每缺一条连线
JUMP_THREAT_VALUE = 80     # 一个可跳吃机会
WHITE_PIECE_VALUE = 2      # 盘上每颗白子（包围材料）

# ===== 计数紧迫度 =====
URGENCY_START = 40         # 无吃子手数超过该值开始施加紧迫度
URGENCY_MAX = 1.0
URGENCY_WHITE_WEIGHT = 90  # 满紧迫度时，黑方每多一个走法对白方的额外不利
URGENCY_SURVIVAL_WEIGHT = 900  # 满紧迫度时，逼近 100 手对黑方的额外价值，
                               # 使白方宁弃子也要在计时前收网

# ===== 重复局面惩罚（只罚白方，黑方乐意重复）=====
REPETITION_PENALTY = 6000

# ===== 搜索参数 =====
SEARCH_TIME_LIMIT = 4.0    # 高级 AI 每步思考时间（秒）
SEARCH_MAX_DEPTH = 12

# MCTS 参数
MCTS_TIME_LIMIT = 2.0
MCTS_EXPLORATION = 1.4
MCTS_ROLLOUT_MAX_PLIES = 120


class _Timeout(Exception):
    pass


# ============ 公开接口 ============

def select_move(board: Board, player: Player, level='beginner', time_limit=None):
    """为 player 选择一步走法；无合法走法时返回 None。

    level: 'beginner'（初级）/ 'advanced'（高级）/ 'mcts'（蒙特卡洛）。
    time_limit: 本手可用的最长思考秒数；None 表示用该等级默认值。
    """
    if level == 'advanced':
        limit = SEARCH_TIME_LIMIT if time_limit is None else float(time_limit)
        return _advanced_select_move(board, player, time_limit=max(0.05, limit))
    if level in ('mcts', 'MCTS', '蒙特卡洛'):
        limit = MCTS_TIME_LIMIT if time_limit is None else float(time_limit)
        return _mcts_select_move(board, player, time_limit=max(0.05, limit))
    return _beginner_select_move(board, player)


# ============ 通用工具 ============

def _fast_clone(board: Board):
    new_board = Board.__new__(Board)
    new_board.grid = [row[:] for row in board.grid]
    new_board.current_player = board.current_player
    new_board.white_reserve = board.white_reserve
    new_board.white_reserve_initial = getattr(board, 'white_reserve_initial', 16)
    new_board.white_captured = board.white_captured
    new_board.no_capture_plies = board.no_capture_plies
    new_board.black_skips = getattr(board, 'black_skips', 0)
    new_board.state_counts = getattr(board, 'state_counts', {})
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


# ============ 局势评估 ============

def _evaluate_black(board: Board, black_legal=None):
    """从黑方视角评估局面（正值 = 黑方有利）。

    - 黑方活动范围越小惩罚越重：黑方优先逃脱，白方乐于收紧包围。
    - 黑子连线越少（角落/边缘）惩罚越大：鼓励白方把黑方逼入角落。
    - 计数紧迫度：越接近 100 手，走法数量的权重越高，
      白方压缩走法的收益、黑方保住走法的收益都被放大。
    """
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
    if mob < ESCAPE_THRESHOLD:
        # 真正逼近被围困时才重罚，平时不要过度防守
        score -= (ESCAPE_THRESHOLD - mob) * ESCAPE_PENALTY

    # 无吃子倒计时越接近 100，黑方"能拖多久"本身就越值钱
    score += urgency * URGENCY_SURVIVAL_WEIGHT

    white_count = 0
    for p in VALID_POINTS:
        piece = board.get(p)
        if piece == Player.white:
            white_count += 1
        elif piece == Player.black:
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
    # 收网信号：若黑方只剩极少走法，白方应尽快把它堵死
    if mob <= 2:
        score -= (3 - mob) * (200 + urgency * 600)
    return score


# ============ 初级 AI ============

def _beginner_select_move(board: Board, player: Player):
    candidates = board.get_legal_moves(player)
    if not candidates:
        return None
    scored = [(_beginner_score(board, move, player), move) for move in candidates]
    scored.sort(key=lambda x: -x[0])
    top_k = min(3, len(scored))
    return random.choice([m for _, m in scored[:top_k]])


def _beginner_score(board: Board, move: Move, player: Player):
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
        if not move.is_placement and _is_white_capturable(next_board, dest):
            score -= 20

    score -= abs(dest.row - 4) * 0.3 + abs(dest.col - 2) * 0.3
    score += random.random() * 3
    return score


# ============ 高级 AI（Negamax + Alpha-Beta + 置换表） ============

def _advanced_select_move(board: Board, player: Player,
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
            return _evaluate_black(board, legal)
        return -_evaluate_black(board)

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


def _order_moves(board: Board, moves, player: Player):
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


# ============ 蒙特卡洛树搜索 ============

class _MCTSNode:
    __slots__ = ('move', 'parent', 'children', 'untried', 'visits', 'value_sum')

    def __init__(self, move=None, parent=None, untried=None):
        self.move = move
        self.parent = parent
        self.children = {}
        self.untried = list(untried or [])
        self.visits = 0
        self.value_sum = 0.0


def _mcts_select_move(board: Board, player: Player, time_limit=MCTS_TIME_LIMIT):
    legal = board.get_legal_moves(player)
    if not legal:
        return None
    if len(legal) == 1:
        return legal[0]

    root = _MCTSNode(untried=legal)
    deadline = time.time() + time_limit

    while True:
        node = root
        sim_board = _fast_clone(board)
        path = [node]

        while not node.untried and node.children:
            node = _mcts_uct_select(node)
            path.append(node)
            sim_board.do_move(node.move)

        if node.untried:
            idx = random.randrange(len(node.untried))
            move = node.untried.pop(idx)
            sim_board.do_move(move)
            child = _MCTSNode(
                move=move, parent=node,
                untried=sim_board.get_legal_moves(sim_board.current_player))
            node.children[move] = child
            node = child
            path.append(node)

        value = _mcts_rollout(sim_board)
        _mcts_backpropagate(path, value)

        if time.time() >= deadline:
            break

    if not root.children:
        return random.choice(legal)

    return max(root.children,
               key=lambda m: (root.children[m].visits,
                              -root.children[m].value_sum))


def _mcts_uct_select(node: _MCTSNode):
    log_parent = math.log(node.visits)
    best_child = None
    best_score = -INF
    for child in node.children.values():
        if child.visits == 0:
            return child
        exploitation = 1.0 - child.value_sum / child.visits
        exploration = MCTS_EXPLORATION * math.sqrt(log_parent / child.visits)
        score = exploitation + exploration
        if score > best_score:
            best_score = score
            best_child = child
    return best_child


def _mcts_terminal(board: Board):
    legal = board.get_legal_moves(board.current_player)
    return board.is_game_over(legal, check_clock=False)


def _mcts_rollout(board: Board):
    for _ in range(MCTS_ROLLOUT_MAX_PLIES):
        terminal, winner = _mcts_terminal(board)
        if terminal:
            return _mcts_value(winner, board.current_player)
        move = _mcts_rollout_move(board)
        if move is None:
            return 0.5
        board.do_move(move)
    return 0.5


def _mcts_value(winner, player: Player):
    if winner is None:
        return 0.5
    return 1.0 if winner == player else 0.0


def _mcts_rollout_move(board: Board):
    player = board.current_player
    moves = board.get_legal_moves(player)
    if not moves:
        return None
    if len(moves) == 1:
        return moves[0]

    scored = []
    for move in moves:
        score = random.random() * 2.0
        if move.is_placement:
            score += sum(1 for nb in ADJACENCY[move.place]
                         if board.get(nb) == Player.black) * 3
        elif player == Player.black:
            if _is_capture_move(board, move):
                score += 60
            score += _empty_neighbors(board, move.end) * 1.5
            score -= sum(1 for nb in ADJACENCY[move.end]
                         if board.get(nb) == Player.white) * 2
        else:
            if _is_white_capturable(board, move.end):
                score -= 15
            score += sum(1 for nb in ADJACENCY[move.end]
                         if board.get(nb) == Player.black) * 3
        scored.append((score, move))

    scored.sort(key=lambda x: -x[0])
    top_k = min(3, len(scored))
    return random.choice([m for _, m in scored[:top_k]])


def _mcts_backpropagate(path, value):
    v = value
    for node in reversed(path):
        node.visits += 1
        node.value_sum += v
        v = 1.0 - v

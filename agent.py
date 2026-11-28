# agent.py
# 基于下棋规则的机器决策模块，支持初级(beginner)与高级(advanced)两个难度。
#
# - 初级 AI：跳吃优先；其余走法用带随机性的启发式，不做深入搜索，
#   从 top-k 中随机选一个，保证"不傻，但也不强"。
# - 高级 AI：带 Alpha-Beta 剪枝的迭代加深 Negamax 搜索，评估函数兼顾
#   吃子、机动性、白子数量与局部战术（可跳吃的机会）。

import math
import random
import time

from gotypes import Player, Point, Move
from goboard_slow import Board, VALID_POINTS, ADJACENCY

# 跳吃的几种位移模式
_JUMP_PATTERNS = [(2, 0), (0, 2), (2, 2), (0, 4)]
_JUMP_PATTERN_SET = set(_JUMP_PATTERNS)

INF = float('inf')
WIN_SCORE = 100000

# MCTS 参数
MCTS_TIME_LIMIT = 2.0            # 每步思考时间（秒）
MCTS_EXPLORATION = 1.4           # UCT 探索系数
MCTS_ROLLOUT_MAX_PLIES = 120     # 模拟对局最大步数，防止无限循环


class _Timeout(Exception):
    pass


# ============ 公开接口 ============

def select_move(board: Board, player: Player, level='beginner'):
    """根据难度等级为 player 选择一步走法；无合法走法时返回 None。

    level: 'beginner'（初级）、'advanced'（高级）或 'mcts'（蒙特卡洛树搜索）
    """
    if level == 'advanced':
        return _advanced_select_move(board, player)
    if level in ('mcts', 'MCTS', '蒙特卡洛'):
        return _mcts_select_move(board, player)
    return _beginner_select_move(board, player)


# ============ 通用工具 ============

def _fast_clone(board: Board):
    """轻量级棋盘克隆，比 Board.clone 快很多（搜索时大量使用）。"""
    new_board = Board.__new__(Board)
    new_board.grid = [row[:] for row in board.grid]
    new_board.current_player = board.current_player
    new_board.white_reserve = board.white_reserve
    new_board.white_captured = board.white_captured
    # 同步计时状态，避免搜索内部克隆体误判超时
    new_board.copy_clock_from(board)
    return new_board


def _is_capture_move(board: Board, move: Move):
    """判断这一步是否是一个"跳吃"走法。"""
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
    """判断 point 处的白子下一步是否会被黑方跳吃。"""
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


# ============ 初级 AI ============

def _beginner_select_move(board: Board, player: Player):
    """初级 AI：会跳吃；其余走法用带随机性的启发式，从 top-k 中随机选。"""
    candidates = board.get_legal_moves(player)
    if not candidates:
        return None

    # 黑方优先跳吃（这条"常识"必须有，否则太傻）
    if player == Player.black:
        captures = [m for m in candidates
                    if not m.is_placement and _is_capture_move(board, m)]
        if captures:
            return random.choice(captures)

    scored = [(_beginner_score(board, move, player), move) for move in candidates]
    scored.sort(key=lambda x: -x[0])

    # 从 top-3 中随机选，制造一定失误率
    top_k = min(3, len(scored))
    return random.choice([m for _, m in scored[:top_k]])


def _beginner_score(board: Board, move: Move, player: Player):
    score = 0.0
    if move.is_placement:
        # 白方布置：放在黑子旁形成围堵
        score += sum(1 for nb in ADJACENCY[move.place]
                     if board.get(nb) == Player.black) * 3
        score -= abs(move.place.row - 4) * 0.3 + abs(move.place.col - 2) * 0.3
    else:
        next_board = _fast_clone(board)
        captured_before = next_board.white_captured
        next_board.do_move(move)

        # 吃子
        score += (next_board.white_captured - captured_before) * 100

        # 白方走子：避免走到可被立即跳吃的位置
        if player == Player.white and _is_white_capturable(next_board, move.end):
            score -= 50

        # 白方走子：靠近黑子形成围堵
        if player == Player.white:
            score += sum(1 for nb in ADJACENCY[move.end]
                         if next_board.get(nb) == Player.black) * 2

        # 位置偏好（略偏中心）
        score -= abs(move.end.row - 4) * 0.3 + abs(move.end.col - 2) * 0.3

    # 随机扰动
    score += random.random() * 3
    return score


# ============ 高级 AI ============

def _advanced_select_move(board: Board, player: Player, time_limit=2.0):
    """高级 AI：迭代加深 + Alpha-Beta 剪枝 Negamax。"""
    legal = board.get_legal_moves(player)
    if not legal:
        return None
    if len(legal) == 1:
        return legal[0]

    deadline = time.time() + time_limit
    best_move = legal[0]

    for depth in range(2, 9):
        try:
            move, _score = _search_root(board, player, depth, deadline)
            best_move = move
        except _Timeout:
            break
        # 剩余时间已不足下一轮 → 停止加深
        if time.time() > deadline - time_limit * 0.5:
            break

    return best_move


def _search_root(board: Board, player: Player, depth: int, deadline: float):
    """根节点搜索：返回最佳走法和其分数。"""
    legal = board.get_legal_moves(player)
    ordered = _order_moves(board, legal, player)

    best_move = ordered[0]
    alpha = -INF
    for move in ordered:
        if time.time() > deadline:
            raise _Timeout
        new_board = _fast_clone(board)
        new_board.do_move(move)
        # negamax 视角：对手视角分数的相反数
        score = -_negamax(new_board, depth - 1, -INF, -alpha, deadline)
        if score > alpha:
            alpha = score
            best_move = move
    return best_move, alpha


def _negamax(board: Board, depth: int, alpha: float, beta: float, deadline: float):
    """从 board.current_player 视角返回分数的 Negamax + Alpha-Beta。"""
    if time.time() > deadline:
        raise _Timeout

    current = board.current_player
    legal = board.get_legal_moves(current)

    # 终局判定
    if board.white_captured >= 11:
        return WIN_SCORE if current == Player.black else -WIN_SCORE
    if not legal:
        # 当前玩家无棋可走 → 当前玩家输
        return -WIN_SCORE

    if depth <= 0:
        if current == Player.black:
            return _evaluate_black(board, legal)   # 复用已算好的合法走法
        return -_evaluate_black(board)

    best = -INF
    for move in _order_moves(board, legal, current):
        new_board = _fast_clone(board)
        new_board.do_move(move)
        score = -_negamax(new_board, depth - 1, -beta, -alpha, deadline)
        if score > best:
            best = score
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break
    return best


def _order_moves(board: Board, moves, player: Player):
    """走法排序：吃子优先，白方布置时优先围堵黑子。"""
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


def _evaluate_black(board: Board, black_legal=None):
    """从黑方视角评估局面（正值 = 黑方有利）。"""
    if board.white_captured >= 11:
        return WIN_SCORE

    if black_legal is None:
        black_legal = board.get_legal_moves(Player.black)
    if not black_legal:
        return -WIN_SCORE  # 黑方被困 → 白胜

    # 核心目标：吃子数（距离获胜还差多少吃子）
    score = board.white_captured * 1000

    # 机动性：黑方越灵活越好
    score += len(black_legal) * 15

    # 白子数量（多了对黑方不利）
    white_count = sum(1 for p in VALID_POINTS if board.get(p) == Player.white)
    score -= white_count * 3

    # 每颗黑子周围的"可跳吃机会"
    for p in VALID_POINTS:
        if board.get(p) != Player.black:
            continue
        for nb in ADJACENCY[p]:
            if board.get(nb) == Player.white:
                dr = nb.row - p.row
                dc = nb.col - p.col
                target = Point(nb.row + dr, nb.col + dc)
                if target in VALID_POINTS and board.get(target) is None:
                    if target in ADJACENCY[nb]:
                        score += 80  # 有可吃白子
    return score


# ============ 蒙特卡洛树搜索（MCTS / UCT） ============

class _MCTSNode:
    """搜索树节点。value_sum 始终以"轮到本节点行棋的一方"为视角。"""

    __slots__ = ('move', 'parent', 'children', 'untried', 'visits', 'value_sum')

    def __init__(self, move=None, parent=None, untried=None):
        self.move = move           # 走到本节点的走法（根节点为 None）
        self.parent = parent
        self.children = {}         # Move -> _MCTSNode
        self.untried = list(untried or [])  # 尚未展开的合法走法
        self.visits = 0
        self.value_sum = 0.0


def _mcts_select_move(board: Board, player: Player, time_limit=MCTS_TIME_LIMIT):
    """MCTS 选步：选择 -> 扩展 -> 模拟 -> 反向传播，限时迭代。"""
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

        # 1) 选择：沿树走到还有未展开走法的节点（或终局节点）
        while not node.untried and node.children:
            node = _mcts_uct_select(node)
            path.append(node)
            sim_board.do_move(node.move)

        # 2) 扩展：展开一步，加入树中
        if node.untried:
            idx = random.randrange(len(node.untried))
            move = node.untried.pop(idx)
            sim_board.do_move(move)
            child = _MCTSNode(
                move=move,
                parent=node,
                untried=sim_board.get_legal_moves(sim_board.current_player),
            )
            node.children[move] = child
            node = child
            path.append(node)

        # 3) 模拟：从当前局面随机对弈至终局，得到以当前行棋方为视角的价值
        value = _mcts_rollout(sim_board)

        # 4) 反向传播：逐层取反，切换到上一层行棋方的视角
        _mcts_backpropagate(path, value)

        if time.time() >= deadline:
            break

    if not root.children:
        return random.choice(legal)

    # 访问次数最多的走法；同次数时取对手价值更低（即我方更优）的
    best_move = max(
        root.children,
        key=lambda m: (root.children[m].visits, -root.children[m].value_sum),
    )
    return best_move


def _mcts_uct_select(node: _MCTSNode):
    """UCT 选择：子节点价值取反（对手视角 -> 当前行棋方视角）再加探索项。"""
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
    """返回 (是否终局, 赢家)；搜索中不按真实时间判平局。"""
    if board.white_captured >= 11:
        return True, Player.black
    if not board.get_legal_moves(board.current_player):
        return True, board.current_player.other
    return False, None


def _mcts_rollout(board: Board):
    """轻量策略模拟，返回以 board.current_player 为视角的价值。"""
    for _ in range(MCTS_ROLLOUT_MAX_PLIES):
        terminal, winner = _mcts_terminal(board)
        if terminal:
            return _mcts_value(winner, board.current_player)
        move = _mcts_rollout_move(board)
        if move is None:
            return 0.5
        board.do_move(move)
    return 0.5  # 达到步数上限按平局处理


def _mcts_value(winner, player: Player):
    if winner is None:
        return 0.5
    return 1.0 if winner == player else 0.0


def _mcts_rollout_move(board: Board):
    """模拟中的走法：带少量随机性的启发式，兼顾速度与棋力。"""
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
                score += 100
            score += sum(1 for nb in ADJACENCY[move.end]
                         if board.get(nb) == Player.white) * 2
        else:
            if _is_white_capturable(board, move.end):
                score -= 30
            score += sum(1 for nb in ADJACENCY[move.end]
                         if board.get(nb) == Player.black) * 2
        scored.append((score, move))

    scored.sort(key=lambda x: -x[0])
    top_k = min(3, len(scored))
    return random.choice([m for _, m in scored[:top_k]])


def _mcts_backpropagate(path, value):
    v = value
    for node in reversed(path):
        node.visits += 1
        node.value_sum += v
        v = 1.0 - v  # 切换回上一层行棋方的视角

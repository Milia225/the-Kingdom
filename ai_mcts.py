# ai_mcts.py
# 蒙特卡洛树搜索（PUCT + 走法先验 + 渐进加宽 + 叶子估值）。
# 叶子估值来源由 VALUE_SOURCE 控制：'cnn'=价值网络，'heuristic'=3 手 rollout + 手写评估。
#
# 依赖边界（结构上的解耦保证）：
#   只允许 import ai_common / ai_eval / ai_mcts_heuristics / goboard_slow / gotypes。
#   **禁止**引用 ai_advanced —— MCTS 的任何改动都不可能通过共享代码影响高级 AI。
# 先验与模拟策略在 ai_mcts_heuristics.py 里，本文件只负责搜索本身。

import math
import os
import random
import time

from gotypes import Player
from goboard_slow import WHITE_CAPTURES_TO_WIN, NO_CAPTURE_PLY_LIMIT
from ai_common import INF, _fast_clone
from mcts_eval import evaluate_black_mcts
import ai_mcts_heuristics as heuristics
from ai_mcts_heuristics import (
    move_score,                    # noqa: F401  (对外再导出，供 agent / 调试脚本使用)
    priors,
    rollout_move,
    # 先验开关与温度的**唯一定义处**在 ai_mcts_heuristics.py（与 priors() 同址），
    # 这里只是名字转发，供 agent.py 与调试脚本按原路径访问；
    # 实际判定用的是下面的 heuristics.MCTS_PRIOR_ENABLED，改一处即全局生效。
    MCTS_PRIOR_ENABLED,            # noqa: F401
    MCTS_PRIOR_TEMP,               # noqa: F401
)

# MCTS 参数
MCTS_TIME_LIMIT = 2.0
MCTS_EXPLORATION = 1.4

MCTS_C_PUCT = 2.0           # PUCT 探索系数
MCTS_WIDEN_C = 2.0          # 加宽上限 ≈ C·√visits
MCTS_WIDEN_ALPHA = 0.5

# 启发式叶子的截断模拟深度（仅 VALUE_SOURCE='heuristic' 时使用）
# 3 手：保留少量前瞻，同时让白方安全落子规则生效（d=0 时它不会被执行）
MCTS_ROLLOUT_DEPTH = 3
# evaluate_black_mcts 的分值 → 黑方胜率的 sigmoid 尺度（分值 ≈ ±尺度 时胜率 ≈ 0.73 / 0.27）
MCTS_VALUE_SCALE = 1500.0

# ===== 叶子估值的来源（价值网络接入口）=====
# 'heuristic'：3 手 rollout + mcts_eval 手写评估（接入价值网络前的行为）
# 'cnn'      ：调用训练好的价值网络（mcts_value_cnn.value）
# 可用环境变量 KINGDOM_VALUE_SOURCE 覆盖；默认 'cnn'，因为实验要求接入价值网络。
# 切到 'cnn' 但权重缺失/结构不符时会直接报错，不会静默回退。
VALUE_SOURCE = os.environ.get("KINGDOM_VALUE_SOURCE", "cnn").strip().lower()
if VALUE_SOURCE not in ("heuristic", "cnn"):
    raise ValueError(
        f"KINGDOM_VALUE_SOURCE 只能是 heuristic / cnn，收到 {VALUE_SOURCE!r}")


class MCTSNode:
    """搜索树节点。

    player 是该节点的行棋方。回传与选择都以它为基准换算，
    因此不依赖"父子一定严格换手"（白方被跳过时父子可能同一方）。
    prior 是“走到这个节点的那一手”的先验概率，priors 是本节点候选走法的先验表。
    """

    __slots__ = ('move', 'player', 'parent', 'children', 'untried',
                 'visits', 'value_sum', 'prior', 'priors')

    def __init__(self, player, move=None, parent=None, untried=None, prior=0.0):
        self.move = move
        self.player = player          # 该节点的行棋方
        self.parent = parent
        self.children = {}
        self.untried = list(untried or [])
        self.visits = 0
        self.value_sum = 0.0          # 该节点行棋方的胜率累计（每次访问一个样本）
        self.prior = prior            # 父→本节点那一手的先验 P
        self.priors = None            # 本节点候选走法的先验表（用到时才算）


def mcts_select_move(board, player: Player, time_limit=MCTS_TIME_LIMIT):
    legal = board.get_legal_moves(player)
    if not legal:
        return None
    if len(legal) == 1:
        return legal[0]

    root = MCTSNode(player=player, untried=legal)
    deadline = time.time() + time_limit

    while True:
        node = root
        sim_board = _fast_clone(board)
        path = [node]

        while True:
            # ===== 展开：按先验从高到低取一手（不再随机），并受加宽上限约束 =====
            if node.untried and len(node.children) < widen_limit(node):
                if node.priors is None:
                    prepare_priors(node, sim_board)
                move = node.untried.pop(0)          # untried 已按先验降序排好
                sim_board.do_move(move)
                child = MCTSNode(
                    player=sim_board.current_player,
                    move=move, parent=node,
                    untried=sim_board.get_legal_moves(sim_board.current_player),
                    prior=node.priors.get(move, 0.0))
                node.children[move] = child
                node = child
                path.append(node)
                break
            # ===== 已展开的子节点：用 PUCT 选一个往下走 =====
            child = uct_select(node)
            if child is None:                       # 无子节点也无未试走法
                break
            node = child
            path.append(node)
            sim_board.do_move(node.move)

        p_black = rollout(sim_board)
        backpropagate(path, p_black)

        if time.time() >= deadline:
            break

    if not root.children:
        return random.choice(legal)

    return max(root.children, key=lambda m: root_key(root, m))


def prepare_priors(node: MCTSNode, board):
    """给本节点所有候选走法算先验，并把 untried 按先验从高到低排好。"""
    moves = list(node.untried)
    node.priors = priors(board, moves, node.player)
    node.untried.sort(key=lambda m: -node.priors.get(m, 0.0))
    return node.priors


def widen_limit(node: MCTSNode):
    """渐进加宽：本节点最多展开多少个子节点。关闭先验时退化为“全宽”。"""
    total = len(node.untried) + len(node.children)
    if total <= 1:
        return total
    if not heuristics.MCTS_PRIOR_ENABLED:
        return total
    limit = int(math.ceil(MCTS_WIDEN_C * (max(1, node.visits) ** MCTS_WIDEN_ALPHA)))
    return max(1, min(total, limit))


def root_key(root: MCTSNode, move):
    """根节点选点：先比访问次数，同访问量时比"根行棋方视角"的胜率。"""
    child = root.children[move]
    rate = child.value_sum / child.visits if child.visits else 0.0
    if child.player is not root.player:
        rate = 1.0 - rate
    return (child.visits, rate)


def uct_select(node: MCTSNode):
    """PUCT 选择：Q + c·P·√N_parent / (1 + n_child)。

    - Q 统一换成“父节点行棋方视角”的收益（子节点存的是它自己那方的胜率）；
      若子节点与父节点同方（白方被跳过），父方收益就是该胜率本身。
    - 未访问的子节点 Q 视为 0.5（中性），靠先验 P 与访问惩罚决定先后，
      不再“强制先把每个子节点都试一遍”——这才给深度留出空间。
    """
    sqrt_parent = math.sqrt(max(1, node.visits))
    c_puct = MCTS_C_PUCT if heuristics.MCTS_PRIOR_ENABLED else MCTS_EXPLORATION
    best_child = None
    best_score = -INF
    for child in node.children.values():
        if child.visits == 0:
            q = 0.5
        else:
            q = child.value_sum / child.visits
            if child.player is not node.player:
                q = 1.0 - q
        prior = child.prior if heuristics.MCTS_PRIOR_ENABLED else 1.0
        score = q + c_puct * prior * sqrt_parent / (1 + child.visits)
        if score > best_score:
            best_score = score
            best_child = child
    return best_child


def terminal(board):
    legal = board.get_legal_moves(board.current_player)
    return board.is_game_over(legal, check_clock=False)


def cnn_value(board):
    """延迟导入价值网络：关闭开关时整个 torch 都不会被加载。"""
    import mcts_value_cnn
    return mcts_value_cnn.value(board)


def value_to_black_win_rate(v, player: Player):
    """行棋方视角的 v ∈ [-1,1] -> 黑方胜率 ∈ [0,1]。"""
    p = (v + 1.0) / 2.0
    return p if player is Player.black else 1.0 - p


def rollout(board):
    """从 board 出发估计“黑方胜率”∈[0,1]。

    VALUE_SOURCE='heuristic'：走 MCTS_ROLLOUT_DEPTH 手，再用 evaluate_black_mcts 打分。
    VALUE_SOURCE='cnn'      ：不走 rollout，叶子直接问价值网络。

    两条路径都先判终局：吃满 11 子 / 100 手 / 困毙 / 重复和 都用精确值 ±1/0，
    重复局面按和（0.5），不会让网络去猜终局。
    """
    if VALUE_SOURCE == "cnn":
        over, winner = terminal(board)
        if over:
            return black_win_rate(winner)
        return value_to_black_win_rate(cnn_value(board), board.current_player)

    for _ in range(MCTS_ROLLOUT_DEPTH):
        over, winner = terminal(board)
        if over:
            return black_win_rate(winner)
        move = rollout_move(board)
        if move is None:
            break
        board.do_move(move)
    return leaf_value(board)


def black_win_rate(winner):
    """终局结果 → 黑方胜率。"""
    if winner is None:
        return 0.5
    return 1.0 if winner is Player.black else 0.0


def leaf_value(board):
    """非终局叶子估值：evaluate_black_mcts 的分值 → 黑方胜率。

    先做“一步胜负检测”：已经终局（吃满 11 子 / 黑方无路可走 / 100 手无吃子）
    就直接返回 ±1 / 1，不经过 sigmoid，避免真实胜负被平滑稀释。
    """
    if board.white_captured >= WHITE_CAPTURES_TO_WIN:
        return 1.0                      # 黑方已吃满 11 子：黑必胜
    black_legal = board.get_legal_moves(Player.black)
    if not black_legal:
        return 0.0                      # 黑方无路可走：白必胜
    if board.no_capture_plies >= NO_CAPTURE_PLY_LIMIT:
        return 1.0                      # 100 手无吃子：黑胜
    score = evaluate_black_mcts(board, black_legal)
    x = score / MCTS_VALUE_SCALE
    if x >= 40.0:
        return 1.0
    if x <= -40.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def value(winner, player: Player):
    """终局赢家 → player 视角的胜率（保留给调试/旧调用使用）。"""
    if winner is None:
        return 0.5
    return 1.0 if winner == player else 0.0


def backpropagate(path, p_black):
    """沿路径回传“黑方胜率”∈[0,1]。

    每个节点按自己的行棋方换算成自己那方的胜率再累加，
    所以不靠逐层取反，父子同一方（白方被跳过）时也天然正确。
    """
    for node in reversed(path):
        node.visits += 1
        node.value_sum += p_black if node.player is Player.black else 1.0 - p_black

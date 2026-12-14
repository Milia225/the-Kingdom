# ai_mcts_heuristics.py
# MCTS 的**启发式层**：走法先验（priors）+ 模拟策略（rollout_move）的**替换点**。
#
# 将来要接神经网络先验/价值网络，只需要改本文件：
#   - priors()        → 换成 (局面 → 各走法先验概率) 的网络输出
#   - rollout_move()  → 换成网络的策略采样（或直接取消模拟、走值网络）
#   - move_score()    → 网络先验不可用时的兜底启发式
# ai_mcts.py 的搜索逻辑（PUCT / 加宽 / 回传 / 选点）一行都不用动。
#
# 依赖边界：只 import ai_common / goboard_slow / gotypes；
# 不依赖 ai_mcts（搜索）也不依赖 ai_eval（评估），保证本文件可被单独替换。
# （例外：PRIOR_SOURCE='cnn' 时会**延迟导入** mcts_prior_cnn，那里才需要 torch；
#   默认 'heuristic' 路径与原来完全一致，不会加载 torch。）

import math
import os
import random

from gotypes import Player, Point
from goboard_slow import VALID_POINTS, ADJACENCY
from features import is_capture_move, is_white_capturable, empty_neighbors

# ===== 白方启发式：堵气收益 =====
WHITE_BLOCK_GAIN = 6.0     # 白方每减少黑方 1 个合法走法（堵住一个气/一个跳吃落点）的分值

# 模拟中白子落在/走到"会被黑方跳吃"的位置的惩罚。
# 白方的目标是贴身围死黑子，所以"贴着黑子"本身不罚，只有能被吃才罚。
WHITE_CAPTURABLE_PENALTY = 30.0

# ===== 走法先验（PUCT + 渐进加宽）的开关与温度 =====
# 先验参数与先验算法同址放置（priors() 只在本文件里消费它们），
# 唯一定义处就是这里；ai_mcts.py 通过模块属性读取，因此改这里即可全局生效。
#
# 开启后：每个节点先按启发式给候选走法算一个先验概率 P，
# UCT 改为 PUCT: Q + c·P·√N_parent/(1+n_child)，并且不再“先把每个子节点都试一遍”，
# 而是按“子节点数 ≈ C·√visits”渐进加宽，从而把预算用在有希望的走法上、把树做深。
MCTS_PRIOR_ENABLED = True
MCTS_PRIOR_TEMP = 12.0      # 先验 softmax 温度（单位：启发式分值）

# ===== 先验的来源（"策略网络雏形"的接入口）=====
# 'heuristic'：手写的 move_score → softmax（默认，行为与接入网络前完全一致）
# 'cnn'      ：调用训练好的 CNN（mcts_prior_cnn.cnn_priors）
# 可以用环境变量 KINGDOM_PRIOR_SOURCE 覆盖，方便不改代码做 A/B：
#   $env:KINGDOM_PRIOR_SOURCE = "cnn"
# 切到 'cnn' 但权重缺失/结构不符时会直接报错，不会静默回退到手写先验。
PRIOR_SOURCE = os.environ.get("KINGDOM_PRIOR_SOURCE", "heuristic").strip().lower()
if PRIOR_SOURCE not in ("heuristic", "cnn"):
    raise ValueError(f"KINGDOM_PRIOR_SOURCE 只能是 heuristic / cnn，收到 {PRIOR_SOURCE!r}")


def white_block_gain(board, point: Point):
    """把一颗白子放到 point（当前为空）后，黑方合法走法的净减少量（近似）。

    只统计与 point 相邻的那些黑子/白子，所以开销是 O(邻居数)：
    - 相邻黑王的自由走法被挡住：+1/个
    - 自己成了可被跳吃的材料，反而给黑王多一个走法：-1/个
    - 本来是黑方跳吃后的落点，现在被占：+1/个
    """
    gain = 0.0
    for nb in ADJACENCY[point]:
        piece = board.get(nb)
        if piece is Player.black:
            gain += 1.0
            dr = point.row - nb.row
            dc = point.col - nb.col
            land = Point(point.row + dr, point.col + dc)
            if land in VALID_POINTS and board.get(land) is None and land in ADJACENCY[point]:
                gain -= 1.0
        elif piece is Player.white:
            # 黑方原本可以“跳吃这颗白子、落在 point”，现在落点被占：+1
            # 黑白中点是 nb，所以起点 = nb 关于 nb 对称的镜像（2*nb - point）
            src = Point(2 * nb.row - point.row, 2 * nb.col - point.col)
            if src in VALID_POINTS and board.get(src) is Player.black and src in ADJACENCY[nb]:
                gain += 1.0
    return gain


def white_vacate_loss(board, point: Point):
    """白子离开 point 后，黑方多出来的合法走法数（近似）。"""
    loss = 0.0
    for nb in ADJACENCY[point]:
        piece = board.get(nb)
        if piece is Player.black:
            loss += 1.0        # 黑王可以直接走进空出来的点
        elif piece is Player.white:
            # 白子离开后，黑方可以跳吃这颗白子落到空出来的点：起点同样是 2*nb - point
            src = Point(2 * nb.row - point.row, 2 * nb.col - point.col)
            if src in VALID_POINTS and board.get(src) is Player.black and src in ADJACENCY[nb]:
                loss += 1.0    # 黑方多一个跳吃走法
    return loss


def move_score(board, move, player: Player):
    """候选走法的确定性启发式打分（不含随机项）。

    用途有两个：
    1. 模拟策略 `rollout_move`：在这里加随机项并从前 3 名里随机选；
    2. 走法先验 `priors`：直接 softmax 成先验概率。

    白方的目标是把黑方“堵死”，所以它的收益按“能减少黑方多少个合法走法”算
    （一个子堵住 2 个走法 ≫ 贴 3 个黑子）；且只需惩罚“会被跳吃”的落点。
    """
    if move.is_placement:
        score = WHITE_BLOCK_GAIN * white_block_gain(board, move.place)
        if is_white_capturable(board, move.place):
            score -= WHITE_CAPTURABLE_PENALTY
        return score
    if player == Player.black:
        score = 0.0
        if is_capture_move(board, move):
            score += 60.0
        score += empty_neighbors(board, move.end) * 1.5
        score -= sum(1 for nb in ADJACENCY[move.end]
                     if board.get(nb) == Player.white) * 2.0
        return score
    score = WHITE_BLOCK_GAIN * (white_block_gain(board, move.end)
                                - white_vacate_loss(board, move.start))
    if is_white_capturable(board, move.end):
        score -= WHITE_CAPTURABLE_PENALTY
    return score


# ===== 白方送子硬护栏（CNN 先验也必须遵守）=====
# 启发式先验里本来就有 is_white_capturable → -30 的惩罚，但 PRIOR_SOURCE='cnn'
# 时这条完全不生效。实测（对 ruler 的 200 局）：
#   执白输的 30 局：25.9% 的落子放下就能被吃，且 100% 存在安全落点；
#   执白赢的 29 局：同样的错误只有 4.6%。
# 平均每局白送 3.5 颗子，而黑方赢只需 11 颗 —— 这是最大的一处白白流血。
# 这里对**任何来源的先验**统一做降权：命中就乘这个系数（≈ 概率打掉 98%）。
#
# A/B 开关（环境变量，默认开启）：
#   KINGDOM_SUICIDE_GUARD=0     关闭护栏，回到原行为（用于对比）
#   KINGDOM_SUICIDE_FACTOR=0.5  改成软惩罚（1.0 = 等于关闭）
SUICIDE_GUARD_ENABLED = os.environ.get(
    "KINGDOM_SUICIDE_GUARD", "1").strip().lower() not in ("0", "false", "no", "off")


def _factor_from_env(default: float) -> float:
    raw = os.environ.get("KINGDOM_SUICIDE_FACTOR")
    if not raw:
        return default
    try:
        return max(0.0, min(1.0, float(raw)))
    except ValueError:
        return default


WHITE_SUICIDE_FACTOR = _factor_from_env(0.02)


def suicide_points(board, moves, player: Player) -> set:
    """这些走法会把白子放/走到“黑方下一步就能跳吃”的点上。"""
    if player != Player.white:
        return set()
    out = set()
    for m in moves:
        target = m.place if m.is_placement else m.end
        if is_white_capturable(board, target):
            out.add(m)
    return out


def apply_suicide_guard(board, table: dict, player: Player,
                        factor: float | None = None) -> dict:
    """把“送子”走法的先验概率乘 factor 后重新归一化。

    ``KINGDOM_SUICIDE_GUARD=0`` 时直接返回原表（A/B 对照用）；
    若全部走法都送子（极端局面），乘完再归一化等于没变，不会把分布抹平。
    """
    if not SUICIDE_GUARD_ENABLED or len(table) <= 1:
        return table
    if factor is None:
        factor = WHITE_SUICIDE_FACTOR
    if factor >= 1.0:
        return table
    bad = suicide_points(board, list(table), player)
    if not bad:
        return table
    out = {m: (p * factor if m in bad else p) for m, p in table.items()}
    total = sum(out.values())
    if total <= 0:
        return table
    return {m: p / total for m, p in out.items()}


def rollout_move(board):
    player = board.current_player
    moves = board.get_legal_moves(player)
    if not moves:
        return None
    if len(moves) == 1:
        return moves[0]

    scored = [(move_score(board, m, player) + random.random() * 2.0, m)
              for m in moves]
    scored.sort(key=lambda x: -x[0])
    top_k = min(3, len(scored))
    return random.choice([m for _, m in scored[:top_k]])


#: CNN 先验的温度（“降火”系数）：``p ∝ p^(1/T)``。
#: 手写先验有自己的 MCTS_PRIOR_TEMP（那是“分值→概率”的换算），两者互不影响。
#: 实测（r2 局面、800 模拟）：策略网先验很尖，T=1 时根节点首选吃掉 88%~98% 的访问，
#: 第二三名只剩 32 次模拟（手写先验是 176 次），搜索实际上只是在给网络的首选盖章。
#:
#: 对 ruler 的 200 局门禁（护栏开、补丁开，唯一差别是温度）：
#:    T=1 ：白 25胜 9负 66和（得分 0.580）
#:    T=2 ：白 48胜18负 34和（得分 0.650）  ← 胜局翻倍、和棋腰斩
#: 所以默认改成 2.0；KINGDOM_PRIOR_TEMP=1.0 可回到旧行为。
CNN_PRIOR_TEMP = float(os.environ.get("KINGDOM_PRIOR_TEMP", "2.0") or 2.0)
if CNN_PRIOR_TEMP <= 0:
    raise ValueError(f"KINGDOM_PRIOR_TEMP 必须 > 0，收到 {CNN_PRIOR_TEMP}")


def _flatten_prior(table: dict, temp: float) -> dict:
    """把一组概率按温度**拉平**：``p ∝ p^(1/T)``，T>1 更平，T=1 原样。

    为什么不叫“温度换算”：手写先验里的 ``MCTS_PRIOR_TEMP`` 干的是“分值 → 概率”
    的**单位换算**（``exp(分数/T)``）；而 CNN 输出的已经是概率，这里的 T
    只负责“降火”，不让一个候选把模拟预算全吞了。两件事用的同一公式，但用途不同。
    """
    if temp <= 1.0 or len(table) <= 1:
        return table
    inv = 1.0 / temp
    out = {m: (p ** inv if p > 0 else 0.0) for m, p in table.items()}
    total = sum(out.values())
    if total <= 0:
        return table
    return {m: p / total for m, p in out.items()}


def _cnn_priors(board, moves, player: Player):
    """延迟导入 CNN 先验：开关为 'heuristic' 时整个 torch 都不会被加载。"""
    import mcts_prior_cnn
    table = mcts_prior_cnn.cnn_priors(board, moves, player)
    return _flatten_prior(table, CNN_PRIOR_TEMP)


def priors(board, moves, player: Player):
    """给候选走法算先验概率（和为 1）。

    来源由 ``PRIOR_SOURCE`` 决定：
      * 'heuristic'：本文件底下的启发式打分 → softmax（默认）；
      * 'cnn'：调用训练好的策略网络（见 mcts_prior_cnn.py）。
    温度 MCTS_PRIOR_TEMP 越小越“信先验”（更陡），越大越接近均匀；
    它只对启发式先验有意义（把分值换算成概率）。CNN 先验另有“降火”温度
    ``CNN_PRIOR_TEMP``（环境变量 KINGDOM_PRIOR_TEMP，默认 1.0 = 原样）。
    """
    if not moves:
        return {}
    if len(moves) == 1:
        return {moves[0]: 1.0}
    if PRIOR_SOURCE == 'cnn':
        return apply_suicide_guard(board, _cnn_priors(board, moves, player), player)
    scores = [move_score(board, m, player) for m in moves]
    if not MCTS_PRIOR_ENABLED:
        uniform = 1.0 / len(moves)
        return apply_suicide_guard(board, {m: uniform for m in moves}, player)
    top = max(scores)
    weights = [math.exp((s - top) / MCTS_PRIOR_TEMP) for s in scores]
    total = sum(weights)
    return apply_suicide_guard(
        board, {m: w / total for m, w in zip(moves, weights)}, player)

"""agent.py
机器决策分发层：beginner（初级）/ advanced（高级）/ mcts（蒙特卡洛）。

AI 实现已按职责拆分，本文件只保留「公开分发 + 向后兼容的名字转发」：
    ai_common.py            公共工具（快速克隆、跳吃判定、紧迫度、局面键）
    ai_eval.py              评估函数：evaluate_black_advanced / evaluate_black_mcts
    ai_beginner.py          初级 AI（启发式打分 + 随机取前 3）
    ai_advanced.py          高级 AI（negamax + alpha-beta + 置换表）
    ai_mcts_heuristics.py   MCTS 的先验与模拟策略（将来换神经网络先验只改这里）
    ai_mcts.py              MCTS 搜索本身（PUCT + 加宽 + 截断模拟）

解耦保证：ai_advanced 不 import ai_mcts / ai_mcts_heuristics，
ai_mcts 不 import ai_advanced；两侧唯一共享的是 ai_common 与 ai_eval，
而评估口径在 ai_eval 里分成两个**独立入口**，改 MCTS 的评估项碰不到高级 AI。

胜负规则（与 goboard_slow.py 一致）：
  - 白胜：黑方无任何合法走法。
  - 黑胜：黑方吃掉 11 颗白子；或连续 100 手黑方无吃子且黑方仍可走子。

高级 AI 的三项关键改进：
  1. 计数紧迫度：no_capture_plies 越接近 100，白方压缩黑方走法的收益越大，
     黑方保住走法的收益也越大。这样白方会"意识到再不收网就输了"。
  2. 重复局面惩罚：白方重复走过同一局面（来回交换）会被扣分，逼它换方案。
  3. 更深的搜索：迭代加深 + Alpha-Beta + 置换表，限时放宽到 4 秒。

向后兼容：本文件 re-export 了拆分前 agent.py 的所有模块级名字（常量与下划线函数），
外部脚本引用 agent.CAPTURE_VALUE / agent._mcts_leaf_value 等不会失败。
注意：运行时直接改 agent.MCTS_* / agent.SEARCH_* 之类的**常量副本不再影响搜索**，
调参请改各自定义模块（ai_mcts.py / ai_mcts_heuristics.py / ai_advanced.py / ai_eval.py）。
"""

from gotypes import Player, Point, Move
from goboard_slow import (Board, VALID_POINTS, ADJACENCY,
                          WHITE_CAPTURES_TO_WIN, NO_CAPTURE_PLY_LIMIT)

# 拆分前 agent.py 把这三个标准库模块也当作模块级名字暴露过
# （外部脚本写过 agent.random.seed(...) 之类），按“旧名字全部保留”的要求原样保留。
import math          # noqa: F401
import random        # noqa: F401
import time          # noqa: F401

from ai_common import (INF, _JUMP_PATTERNS, _JUMP_PATTERN_SET,
                       URGENCY_START, URGENCY_MAX,
                       _fast_clone, _is_capture_move, _is_white_capturable,
                       _empty_neighbors, _urgency, _pos_key)
from ai_eval import (WIN_SCORE, CAPTURE_VALUE, MOBILITY_VALUE, KING_MOB_NORM,
                     BLOCK_PRESSURE, ESCAPE_THRESHOLD, ESCAPE_PENALTY,
                     EDGE_PENALTY, JUMP_THREAT_VALUE, WHITE_PIECE_VALUE,
                     URGENCY_WHITE_WEIGHT, URGENCY_SURVIVAL_WEIGHT,
                     evaluate_black_advanced, evaluate_black_mcts)
from ai_beginner import beginner_select_move, beginner_score
from ai_advanced import (_Timeout, SEARCH_TIME_LIMIT, SEARCH_MAX_DEPTH,
                         REPETITION_PENALTY, advanced_select_move,
                         _search_root, _negamax, _order_moves)
from ai_mcts_heuristics import (WHITE_BLOCK_GAIN, WHITE_CAPTURABLE_PENALTY,
                                white_block_gain, white_vacate_loss,
                                move_score, rollout_move, priors)
from ai_mcts import (MCTS_TIME_LIMIT, MCTS_EXPLORATION,
                     MCTS_PRIOR_ENABLED, MCTS_PRIOR_TEMP, MCTS_C_PUCT,
                     MCTS_WIDEN_C, MCTS_WIDEN_ALPHA, MCTS_ROLLOUT_DEPTH,
                     MCTS_VALUE_SCALE, MCTSNode, mcts_select_move,
                     prepare_priors, widen_limit, root_key, uct_select,
                     terminal, rollout, black_win_rate, leaf_value, value,
                     backpropagate)


# ============ 公开接口 ============

def select_move(board: Board, player: Player, level='beginner', time_limit=None):
    """为 player 选择一步走法；无合法走法时返回 None。

    level: 'beginner'（初级）/ 'advanced'（高级）/ 'mcts'（蒙特卡洛）。
    time_limit: 本手可用的最长思考秒数；None 表示用该等级默认值。
    """
    if level == 'advanced':
        limit = SEARCH_TIME_LIMIT if time_limit is None else float(time_limit)
        return advanced_select_move(board, player, time_limit=max(0.05, limit))
    if level in ('mcts', 'MCTS', '蒙特卡洛'):
        limit = MCTS_TIME_LIMIT if time_limit is None else float(time_limit)
        return mcts_select_move(board, player, time_limit=max(0.05, limit))
    return beginner_select_move(board, player)


# ============ 向后兼容的名字转发（拆分前的旧名字）============

# 评估函数：
#   拆分前 agent._evaluate_black(board, legal, steep=False/True) 是两个口径共用的入口；
#   现在正文只有 ai_eval 里的两个独立函数，本模块保留两个旧入口名：
#     agent._evaluate_black      → 高级 AI 口径（即原默认口径）
#     agent._evaluate_black_mcts → MCTS 口径
_evaluate_black = evaluate_black_advanced
_evaluate_black_mcts = evaluate_black_mcts

# 初级 AI
_beginner_select_move = beginner_select_move
_beginner_score = beginner_score

# 高级 AI
_advanced_select_move = advanced_select_move

# MCTS
_MCTSNode = MCTSNode
_mcts_select_move = mcts_select_move
_mcts_prepare_priors = prepare_priors
_mcts_priors = priors
_mcts_widen_limit = widen_limit
_mcts_root_key = root_key
_mcts_uct_select = uct_select
_mcts_terminal = terminal
_mcts_rollout = rollout
_mcts_black_win_rate = black_win_rate
_mcts_leaf_value = leaf_value
_mcts_value = value
_mcts_backpropagate = backpropagate

# MCTS 启发式（先验 / 模拟策略）
_white_block_gain = white_block_gain
_white_vacate_loss = white_vacate_loss
_mcts_move_score = move_score
_mcts_rollout_move = rollout_move

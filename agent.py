"""agent.py
机器决策分发层：beginner（初级）/ advanced（高级）/ mcts（蒙特卡洛）/ CNN。

本文件只保留「公开分发 + 向后兼容的名字转发」，真正的实现在各自模块里：

    gotypes / goboard_slow      游戏规则真相（都不属于 AI）
    features.py                 「事实层」：邻居、跳吃、可吃性、紧迫度整形——**零权重**
    ai_common.py                棋盘级工具（快速克隆、局面指纹）+ 旧名字兼容

    深度搜索（互不引用的两支之一）
      ds_board.py               深度搜索专用快速棋盘（make/unmake + Zobrist + int 走法）
      ds_eval.py                深度搜索**专用权重表** + evaluate_black_advanced
      ai_advanced.py            迭代加深 + PVS + 置换表 + 杀手/历史 + LMR + 静止搜索

    蒙特卡洛（互不引用的另一支）
      mcts_eval.py              MCTS**专用权重表** + evaluate_black_mcts
      ai_mcts_heuristics.py     先验与模拟策略（换神经网络先验只改这里）
      ai_mcts.py                PUCT + 加宽 + 截断模拟

解耦保证（这次真正落实的部分）：
  1. 深度搜索只 import ds_board / ds_eval / features，**不碰** MCTS 任何模块；
  2. MCTS 只 import mcts_eval / ai_mcts_heuristics / features / ai_common；
  3. 两套评估权重各自定义在 ds_eval.py / mcts_eval.py，以前共用的 _score_common 已拆掉，
     因此改任何一方的权重都不会改变另一方的输出（可以用 ai_eval.py 保留的旧入口做快照对比）。

胜负规则（与 goboard_slow.py 一致）：
  - 白胜：黑方无任何合法走法。
  - 黑胜：黑方吃掉 11 颗白子；或连续 100 手黑方无吃子且黑方仍可走子。

向后兼容：本文件仍然 re-export 了拆分前 agent.py 的所有模块级名字（常量与下划线函数），
外部脚本引用 agent.CAPTURE_VALUE / agent._mcts_leaf_value 等不会失败。
注意：调参请改各自定义模块——
    深度搜索：ai_advanced.py（时限/深度/剪枝参数）、ds_eval.py（评估权重）
    MCTS：ai_mcts.py（搜索参数）、ai_mcts_heuristics.py（先验/模拟）、mcts_eval.py（评估权重）
"""

from gotypes import Player, Point, Move
from goboard_slow import (Board, VALID_POINTS, ADJACENCY,
                          WHITE_CAPTURES_TO_WIN, NO_CAPTURE_PLY_LIMIT)

# 拆分前 agent.py 把这三个标准库模块也当作模块级名字暴露过
# （外部脚本写过 agent.random.seed(...) 之类），按“旧名字全部保留”的要求原样保留。
import math          # noqa: F401
import random        # noqa: F401
import time          # noqa: F401

# ---- 事实层 / 棋盘工具 ----
from features import (JUMP_PATTERNS, JUMP_PATTERN_SET,
                      is_capture_move, is_white_capturable,
                      empty_neighbors, urgency)
from ai_common import (INF, _JUMP_PATTERNS, _JUMP_PATTERN_SET,
                       URGENCY_START, URGENCY_MAX,
                       _fast_clone, _is_capture_move, _is_white_capturable,
                       _empty_neighbors, _urgency, _pos_key)

# ---- 深度搜索自己的评估（权重唯一定义处：ds_eval.py）----
from ds_eval import (WIN_SCORE, CAPTURE_VALUE, MOBILITY_VALUE,
                     ESCAPE_THRESHOLD, ESCAPE_PENALTY,
                     EDGE_PENALTY, JUMP_THREAT_VALUE, WHITE_PIECE_VALUE,
                     URGENCY_WHITE_WEIGHT, URGENCY_SURVIVAL_WEIGHT,
                     evaluate_black_advanced)
# ---- MCTS 自己的评估（权重唯一定义处：mcts_eval.py）----
from mcts_eval import (KING_MOB_NORM, BLOCK_PRESSURE, evaluate_black_mcts)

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

def select_move(board: Board, player: Player, level='beginner', time_limit=None,
                model_path=None):
    """为 player 选择一步走法；无合法走法时返回 None。

    level: 'beginner'（初级）/ 'advanced'（高级）/ 'mcts'（蒙特卡洛）/
           'cnn_basic' / 'cnn_advanced' / 'cnn_master'（CNN 三档难度）。
    time_limit: 本手可用的最长思考秒数；None 表示用该等级默认值。
    model_path: CNN AI 用的 .pt 权重路径；None 时按 cnn.ai 的默认顺序查找。
    """
    if level in ('cnn_basic', 'cnn_advanced', 'cnn_master'):
        # 延迟导入：不玩 CNN 时不必把 torch 拉进 GUI 进程
        from cnn.ai import select_move as select_cnn_move
        return select_cnn_move(board, player, level, time_limit, model_path)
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

# ai_eval.py  ← **已弃用，仅保留兼容**
#
# 拆分前这里同时装着"事实"和"两套权重"，并且两个入口共用一个 _score_common()，
# 所以改任何一个公共项都会同时改变高级 AI 与 MCTS。现在：
#
#     事实      → features.py
#     深度搜索的权重/评估 → ds_eval.py    （evaluate_black_advanced）
#     MCTS 的权重/评估   → mcts_eval.py  （evaluate_black_mcts）
#     棋盘工具  → ai_common.py
#
# 本文件只做名字转发，供尚未迁移的外部脚本使用。**不要在这里改数值**：
# 下面这些常量只是 ds_eval 的快照副本，改它们不会影响任何搜索。
# 要调深度搜索请改 ds_eval.py，要调 MCTS 请改 mcts_eval.py。

from ai_common import _urgency  # noqa: F401  (旧接口)
from ds_eval import (  # noqa: F401
    WIN_SCORE, CAPTURE_VALUE, MOBILITY_VALUE, ESCAPE_THRESHOLD, ESCAPE_PENALTY,
    EDGE_PENALTY, JUMP_THREAT_VALUE, WHITE_PIECE_VALUE,
    URGENCY_START, URGENCY_MAX, URGENCY_WHITE_WEIGHT, URGENCY_SURVIVAL_WEIGHT,
    evaluate_black_advanced,
)
from mcts_eval import (  # noqa: F401
    KING_MOB_NORM, BLOCK_PRESSURE, evaluate_black_mcts,
)

__all__ = ['evaluate_black_advanced', 'evaluate_black_mcts', '_urgency']

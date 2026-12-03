# cnn/__init__.py
"""国王与大臣棋的三层卷积动作决策模型（PyTorch 实现）。"""

from cnn.encoding import NUM_ACTIONS, NUM_PLANES
from cnn.model import KingdomCNN

__all__ = ["KingdomCNN", "NUM_ACTIONS", "NUM_PLANES"]

# cnn/model.py
"""三层卷积神经网络动作决策模型。

结构
====
::

    输入 (7, 9, 5)
      -> Conv2d(7, 32, 3, padding=1) + BN + ReLU
      -> Conv2d(32, 64, 3, padding=1) + BN + ReLU
      -> Conv2d(64, 64, 3, padding=1) + BN + ReLU
      -> Flatten(2880)
      -> Linear(2880, 256) + ReLU + Dropout
      -> Linear(256, 1406)
      -> Softmax（决策时输出概率分布）

说明：训练使用 ``nn.CrossEntropyLoss``，它内部等价于
``LogSoftmax + NLLLoss``，即"softmax 输出 + 分类交叉熵"的组合；
推理时 :meth:`KingdomCNN.predict_proba` 显式给出 softmax 概率。
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cnn.encoding import (
    BOARD_COLS, BOARD_ROWS, NUM_ACTIONS, NUM_PLANES,
)


class KingdomCNN(nn.Module):
    """国王与大臣棋的 3 层卷积动作策略网络。"""

    def __init__(self, in_planes: int = NUM_PLANES,
                 num_actions: int = NUM_ACTIONS,
                 channels: tuple[int, int, int] = (32, 64, 64),
                 hidden: int = 256, dropout: float = 0.3):
        super().__init__()
        c1, c2, c3 = channels
        # ---- 3 层卷积 ----
        self.conv1 = nn.Conv2d(in_planes, c1, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(c1)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(c2)
        self.conv3 = nn.Conv2d(c2, c3, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(c3)
        self.pool = nn.MaxPool2d(2, ceil_mode=True)   # 可选：保留全分辨率再试

        flat = c3 * BOARD_ROWS * BOARD_COLS
        # ---- 全连接分类头 ----
        self.fc1 = nn.Linear(flat, hidden)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, num_actions)
        self.softmax = nn.Softmax(dim=1)              # 最后一层 softmax

        self.num_actions = num_actions
        self.hidden = hidden

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """返回未归一化的 logits，供 CrossEntropyLoss 使用。"""
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """返回 softmax 概率分布 ``(batch, num_actions)``。"""
        return self.softmax(self.forward(x))

    @torch.no_grad()
    def predict_action(self, x: torch.Tensor, mask: torch.Tensor | None = None
                       ) -> torch.Tensor:
        """输出概率最大的动作下标；``mask`` 可屏蔽非法动作。"""
        logits = self.forward(x)
        if mask is not None:
            logits = logits.masked_fill(~mask.bool(), float("-inf"))
        return logits.argmax(dim=1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    net = KingdomCNN()
    total = count_parameters(net)
    dummy = torch.zeros(4, NUM_PLANES, BOARD_ROWS, BOARD_COLS)
    logits = net(dummy)
    probs = net.predict_proba(dummy)
    print("parameters:", f"{total:,}")
    print("logits:", tuple(logits.shape), "probs:", tuple(probs.shape))
    print("prob sum:", probs.sum(dim=1).tolist())

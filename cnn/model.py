# cnn/model.py
"""卷积神经网络动作决策模型（卷积层数可配置，默认 5 层）。

结构（默认 5 层卷积）::

    输入 (7, 9, 5)
      -> Conv2d(7  -> 32, 3, padding=1) + BN + ReLU
      -> Conv2d(32 -> 64, 3, padding=1) + BN + ReLU
      -> Conv2d(64 -> 64, 3, padding=1) + BN + ReLU
      -> Conv2d(64 -> 64, 3, padding=1) + BN + ReLU
      -> Conv2d(64 -> 64, 3, padding=1) + BN + ReLU
      -> Flatten(2880)
      -> Linear(2880, 256) + ReLU + Dropout
      -> Linear(256, 1406)
      -> Softmax（决策时输出概率分布）

层数不再是硬编码：卷积层数 = ``len(channels)``，也可以用 ``num_layers=n``
直接按 (32, 64, 64, ...) 的通道表生成。

几点说明
========
* 棋盘只有 9x5=45 格（37 个有效点）。3x3 卷积每层把感受野向外扩 1 跳，
  这块棋盘的**图直径是 8 跳**，所以 5 层能覆盖大部分长程关系，
  8 层才能任意两点互通；10 层以上只增加非线性表达，不再增加"看得多远"。
* 加深卷积对参数量影响很小（3 -> 5 层只多约 7 万），真正的代价是推理延迟：
  MCTS 每个叶子都要一次前向，所以层数直接换模拟次数。
* 训练使用 ``nn.CrossEntropyLoss``（内部等价于 LogSoftmax + NLLLoss，
  即"softmax 输出 + 分类交叉熵"）；推理时 :meth:`KingdomCNN.predict_proba`
  显式给出 softmax 概率。
* **旧 checkpoint 兼容性**：``cnn/runs/masked/*.pt`` 是 3 层模型训出来的，
  用现在的默认 5 层构造会加载失败。需要复现旧模型时用
  ``KingdomCNN(channels=(32, 64, 64))``。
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

#: 默认卷积通道表 —— 长度就是层数（作业要求 5 层）
CONV_CHANNELS: tuple[int, ...] = (32, 64, 64, 64, 64)


def channels_for_layers(num_layers: int, base: int = 32, wide: int = 64) -> tuple[int, ...]:
    """按层数生成通道表：首层 ``base``，其余 ``wide``。

    ``channels_for_layers(3) -> (32, 64, 64)``（与旧模型一致，便于加载旧权重）
    """
    if num_layers < 1:
        raise ValueError(f"num_layers 必须 >= 1，收到 {num_layers}")
    return (base,) + (wide,) * (num_layers - 1)


class KingdomCNN(nn.Module):
    """国王与大臣棋的卷积动作策略网络（层数可配置）。"""

    def __init__(self, in_planes: int = NUM_PLANES,
                 num_actions: int = NUM_ACTIONS,
                 channels: tuple[int, ...] = CONV_CHANNELS,
                 hidden: int = 256, dropout: float = 0.3,
                 num_layers: int | None = None):
        """
        参数
        ----
        channels : 卷积通道表，长度 = 卷积层数（默认 5 层）。
        num_layers : 若给出，则忽略 ``channels``，按 (32, 64, 64, ...) 自动生成；
                     只想改层数时用它最方便，例如 ``KingdomCNN(num_layers=10)``。
        """
        super().__init__()
        if num_layers is not None:
            channels = channels_for_layers(num_layers)
        channels = tuple(int(c) for c in channels)
        if not channels:
            raise ValueError("channels 不能为空（至少 1 层卷积）")

        self.in_planes = in_planes
        self.num_actions = num_actions
        self.channels = channels
        self.num_layers = len(channels)
        self.hidden = hidden

        # ---- 卷积主干：逐层 Conv -> BN，激活在 forward 里做 ----
        convs, bns = [], []
        prev = in_planes
        for out_channels in channels:
            convs.append(nn.Conv2d(prev, out_channels, kernel_size=3, padding=1))
            bns.append(nn.BatchNorm2d(out_channels))
            prev = out_channels
        self.convs = nn.ModuleList(convs)
        self.bns = nn.ModuleList(bns)

        # ---- 全连接分类头 ----
        flat = channels[-1] * BOARD_ROWS * BOARD_COLS
        self.fc1 = nn.Linear(flat, hidden)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, num_actions)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """返回未归一化的 logits，供 CrossEntropyLoss 使用。"""
        for conv, bn in zip(self.convs, self.bns):
            x = F.relu(bn(conv(x)))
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
    for layers in (3, 5, 10):
        net = KingdomCNN(num_layers=layers)
        dummy = torch.zeros(4, NUM_PLANES, BOARD_ROWS, BOARD_COLS)
        logits = net(dummy)
        probs = net.predict_proba(dummy)
        print(f"layers={layers:2d} channels={net.channels} "
              f"parameters={count_parameters(net):,} "
              f"logits={tuple(logits.shape)} prob_sum={probs.sum(dim=1).tolist()}")

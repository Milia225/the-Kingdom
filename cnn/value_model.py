# cnn/value_model.py
"""国王与大臣棋：价值网络（Value Network）。

结构（默认 5 层卷积，与策略网络同构）::

    输入 (7, 9, 5)
      -> Conv2d(7  -> 32, 3, padding=1) + BN + ReLU
      -> Conv2d(32 -> 64, 3, padding=1) + BN + ReLU
      -> Conv2d(64 -> 64, 3, padding=1) + BN + ReLU
      -> Conv2d(64 -> 64, 3, padding=1) + BN + ReLU
      -> Conv2d(64 -> 64, 3, padding=1) + BN + ReLU
      -> Flatten(2880)
      -> Linear(2880, 256) + ReLU + Dropout
      -> Linear(256, 3) + Softmax

设计说明
========
* **层数**：默认 5 层。老师建议 5~10 层；这个棋盘只有 9x5=45 格，
  5 层已经足够表达局部战术与全局胜负倾向，再加深主要增加推理延迟
  （价值网络在 MCTS 里是热路径，每次模拟的叶子都要前向一次）。
  ``num_layers`` 仅作为通用配置保留，默认就是 5 层。
* **输出**：3 类分类，类别顺序固定为

  ==== ========== ==========================
  下标 含义       对 z 的取值
  ==== ========== ==========================
  0    负（输）    z = -1
  1    和棋        z =  0
  2    胜          z = +1
  ==== ========== ==========================

  之所以用 3 类而不是单标量 sigmoid：这个棋和棋比例不低（重复局面判和），
  3 类 softmax 能显式表达“只能和”的局面；同时“softmax + 分类交叉熵”
  也正好符合实验要求。
* **标量 v**：由 3 类概率折算

      v = P(win) - P(loss)  ∈ [-1, 1]

  v 永远是**当前行棋方视角**（与 MCTS 节点 ``node.player`` 对齐）。
  黑方视角的胜率用 :func:`value_to_black_win_rate` 换算。
* **损失**：训练时用 ``nn.CrossEntropyLoss`` / ``F.cross_entropy``，
  输入是 :meth:`KingdomValueNet.forward` 返回的 logits（内部等价于
  LogSoftmax + NLLLoss，即“softmax + 分类交叉熵”）；推理时
  :meth:`predict_proba` 显式给出 softmax 概率。
* **BatchNorm**：训练时 batch 至少 2；推理（eval 模式）batch=1 没问题。

用法::

    from cnn.value_model import KingdomValueNet, value_to_black_win_rate

    net = KingdomValueNet()                 # 5 层
    logits = net(x)                         # (batch, 3)，供 CE 使用
    v = net.predict_value(x)                # (batch,)，行棋方视角 ∈ [-1, 1]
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

from cnn.encoding import BOARD_COLS, BOARD_ROWS, NUM_PLANES

#: 默认卷积通道表 —— 长度就是层数（5 层，与策略网络一致）
VALUE_CONV_CHANNELS: tuple[int, ...] = (32, 64, 64, 64, 64)

#: 价值网络的 3 个类别；顺序一旦确定就不要改，否则旧 checkpoint 的语义会错位
NUM_VALUE_CLASSES = 3
VALUE_LOSS = 0      # 负
VALUE_DRAW = 1      # 和
VALUE_WIN = 2       # 胜


def channels_for_layers(num_layers: int, base: int = 32, wide: int = 64) -> tuple[int, ...]:
    """按层数生成通道表：首层 ``base``，其余 ``wide``。

    与 ``cnn.model.channels_for_layers`` 的规则保持一致，
    这样策略网络和价值网络可以用同一套层数参数做对照实验。
    """
    if num_layers < 1:
        raise ValueError(f"num_layers 必须 >= 1，收到 {num_layers}")
    return (base,) + (wide,) * (num_layers - 1)


class KingdomValueNet(nn.Module):
    """国王与大臣棋的价值网络：输入局面，输出 3 类胜负概率与标量 v。"""

    def __init__(self, in_planes: int = NUM_PLANES,
                 channels: tuple[int, ...] = VALUE_CONV_CHANNELS,
                 hidden: int = 256, dropout: float = 0.1,
                 num_layers: int | None = None):
        """
        参数
        ----
        in_planes : 输入特征平面数，默认与 ``cnn.encoding.NUM_PLANES`` 一致。
        channels  : 卷积通道表，长度 = 卷积层数（默认 5 层）。
        hidden    : 全连接隐藏层宽度。
        dropout   : 价值网络建议 0.1~0.2；比策略网络轻，避免 v 抖动。
        num_layers: 若给出，则忽略 ``channels``，按 (32, 64, 64, ...) 自动生成。
        """
        super().__init__()
        if num_layers is not None:
            channels = channels_for_layers(num_layers)
        channels = tuple(int(c) for c in channels)
        if not channels:
            raise ValueError("channels 不能为空（至少 1 层卷积）")

        self.in_planes = in_planes
        self.channels = channels
        self.num_layers = len(channels)
        self.hidden = hidden
        self.num_classes = NUM_VALUE_CLASSES

        # ---- 卷积主干：逐层 Conv -> BN，激活在 forward 里做 ----
        convs, bns = [], []
        prev = in_planes
        for out_channels in channels:
            convs.append(nn.Conv2d(prev, out_channels, kernel_size=3, padding=1))
            bns.append(nn.BatchNorm2d(out_channels))
            prev = out_channels
        self.convs = nn.ModuleList(convs)
        self.bns = nn.ModuleList(bns)

        # ---- 全连接价值头 ----
        flat = channels[-1] * BOARD_ROWS * BOARD_COLS
        self.fc1 = nn.Linear(flat, hidden)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, NUM_VALUE_CLASSES)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """返回未归一化的 3 类 logits ``(batch, 3)``，供 CrossEntropyLoss 使用。"""
        for conv, bn in zip(self.convs, self.bns):
            x = F.relu(bn(conv(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """返回 softmax 概率 ``(batch, 3)``，列顺序为 [负, 和, 胜]。"""
        return self.softmax(self.forward(x))

    @torch.no_grad()
    def predict_value(self, x: torch.Tensor) -> torch.Tensor:
        """返回标量价值 v ``(batch,)``：``P(win) - P(loss)`` ∈ [-1, 1]。

        v 是**当前行棋方视角**；MCTS 回传前请用
        :func:`value_to_black_win_rate` 换算成黑方视角。
        """
        proba = self.predict_proba(x)
        return proba[:, VALUE_WIN] - proba[:, VALUE_LOSS]


def value_from_proba(proba: torch.Tensor) -> torch.Tensor:
    """把 ``(..., 3)`` 的类别概率折算成标量 v = P(win) - P(loss)。"""
    return proba[..., VALUE_WIN] - proba[..., VALUE_LOSS]


def value_to_win_prob(v):
    """标量/张量 v ∈ [-1,1] -> 行棋方胜率 ∈ [0,1]。和棋按 0.5 计入期望。"""
    return (v + 1.0) / 2.0


def value_to_black_win_rate(v, black_to_move: bool):
    """把“行棋方视角”的 v 换算成黑方胜率，供 MCTS 回传统一使用。"""
    p = value_to_win_prob(v)
    return p if black_to_move else 1.0 - p


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    for layers in (5, 10):
        net = KingdomValueNet(num_layers=layers)
        dummy = torch.zeros(4, NUM_PLANES, BOARD_ROWS, BOARD_COLS)
        logits = net(dummy)
        probs = net.predict_proba(dummy)
        v = net.predict_value(dummy)
        print(f"layers={layers:2d} channels={net.channels} "
              f"parameters={count_parameters(net):,} "
              f"logits={tuple(logits.shape)} "
              f"prob_sum={[round(float(s), 6) for s in probs.sum(dim=1)]} "
              f"v={[round(float(x), 4) for x in v]}")

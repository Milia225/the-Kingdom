# cnn/predict.py
"""用训练好的模型做动作决策 / 单局面复盘演示。

示例::

    # 看某局第 30 手之前的局面，模型给出的前 5 个候选动作
    python cnn/predict.py --sgf cleanqipu/036.sgf --ply 30

    # 不指定 --ply 时取整局最后一手之前
    python cnn/predict.py --sgf cleanqipu/026.sgf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cnn.encoding import (
    action_to_text, encode_board, legal_mask,
)
from cnn.model import KingdomCNN
from goboard_slow import Board
from gotypes import Player
from sgf import SGFGame

SYMBOL = {None: ".", Player.black: "K", Player.white: "M"}


def load_model(path: Path, device: torch.device) -> KingdomCNN:
    """加载 ``train.py`` 保存的 checkpoint。"""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = KingdomCNN().to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


@torch.no_grad()
def choose_move(model: KingdomCNN, board: Board, topk: int = 5,
                device: torch.device | None = None) -> list[tuple[int, float]]:
    """返回 ``[(动作下标, 概率), ...]``，已按合法动作过滤并降序排列。"""
    device = device or next(model.parameters()).device
    x = torch.from_numpy(encode_board(board)).unsqueeze(0).to(device)
    probs = model.predict_proba(x)[0].cpu()
    mask = torch.from_numpy(legal_mask(board))
    probs = probs.masked_fill(~mask, 0.0)
    total = probs.sum()
    if total > 0:
        probs = probs / total
    k = min(topk, int(mask.sum()))
    values, indices = probs.topk(k)
    return list(zip(indices.tolist(), values.tolist()))


def print_board(board: Board) -> None:
    print("   0 1 2 3 4")
    for r in range(9):
        cells = []
        for c in range(5):
            from gotypes import Point
            p = Point(r, c)
            cells.append(SYMBOL[board.get(p)] if board.is_on_board(p) else " ")
        print(f"{r}  " + " ".join(cells))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="CNN 动作决策演示")
    parser.add_argument("--sgf", type=Path, required=True)
    parser.add_argument("--model", type=Path,
                        default=ROOT / "cnn" / "runs" / "best_model.pt")
    parser.add_argument("--ply", type=int, default=None,
                        help="回放到第几手之前（默认整局最后一手）")
    parser.add_argument("--topk", type=int, default=5)
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.model, device)

    game = SGFGame.from_sgf(args.sgf.read_text(encoding="utf-8"))
    stop = len(game.moves) - 1 if args.ply is None else min(
        args.ply, len(game.moves))
    stop = max(stop, 0)

    board = Board()
    board.stop_clock()
    for _player, move, _c in game.moves[:stop]:
        board.do_move(move)

    print(f"game: {args.sgf.name}  result: {game.result}  "
          f"ply: {stop}/{len(game.moves)}")
    print_board(board)
    print(f"side to move: {board.current_player.name}")

    candidates = choose_move(model, board, args.topk, device)
    for rank, (idx, prob) in enumerate(candidates, 1):
        print(f"  top{rank}: {action_to_text(idx):<28} p={prob:.4f}")

    if stop < len(game.moves):
        player, move, _c = game.moves[stop]
        from cnn.encoding import encode_move
        target = encode_move(move)
        ranks = [i for i, (idx, _p) in enumerate(candidates) if idx == target]
        hit = f"top{ranks[0] + 1}" if ranks else "not in top-k"
        print(f"actual move: {action_to_text(target)}  ({hit})")


if __name__ == "__main__":
    main()

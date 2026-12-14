# cnn/arena_policy.py
"""**纯策略网对打**：不下 MCTS，直接比两个策略网自己的棋力。

为什么需要它
============
门禁（MCTS vs ruler）一次要 1~2 小时。而"这轮 π 训练到底有没有用"这个问题，
先用**纯策略网直选**打一场就能回答：每手只做一次前向（~1ms），
200 局大约 **20 秒**。先看这里，有必要再花钱打门禁。

它衡量的是"网络自己的直觉"，不含搜索。所以：
    * 策略网变强 → 这里一定看得出来
    * 但这里变强 ≠ 带 MCTS 也变强（搜索会补一部分），所以它是**前置筛子**，不是最终结论

用法
====
    python cnn/arena_policy.py --a cnn/runs/policy_r2/best_model.pt ^
                               --b cnn/runs/policy_r3/best_model.pt --games 200

    # 两边都和"老师"比，看新策略离搜索的偏好更近还是更远（顺带输出一致率）
    python cnn/arena_policy.py --a ... --b ... --games 100 --max-plies 200

判读
====
    得分率 = (胜 + 0.5*和) / 局数，**和棋算 0.5**
    注意：这游戏和棋很多，所以看得分率而不是"胜率"；样本少时看 95% 区间。
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cnn.encoding import decode_action, encode_board, encode_move, legal_mask
from cnn.model import KingdomCNN
from ai_mcts_heuristics import suicide_points
from goboard_slow import Board
from gotypes import Player

CACHE: dict[str, tuple] = {}


def load_net(path: Path, device):
    key = str(path)
    if key in CACHE:
        return CACHE[key]
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    conv = sorted((k for k in state if k.startswith("convs.") and k.endswith(".weight")),
                  key=lambda s: int(s.split(".")[1]))
    net = KingdomCNN(in_planes=int(state[conv[0]].shape[1]),
                     num_actions=int(state["fc2.weight"].shape[0]),
                     channels=tuple(int(state[k].shape[0]) for k in conv),
                     hidden=int(state["fc1.weight"].shape[0]))
    net.load_state_dict(state)
    net.to(device).eval()
    CACHE[key] = (net, device)
    return CACHE[key]


@torch.no_grad()
def pick(net, device, board, player, legal, guard: bool = False):
    if len(legal) == 1:
        return legal[0]
    x = torch.from_numpy(encode_board(board)).unsqueeze(0).to(device)
    logits = net(x)[0]
    mask = torch.from_numpy(legal_mask(board, player, legal)).to(device)
    logits = logits.masked_fill(~mask, float("-inf"))
    if guard and player is Player.white:
        # 白方送子硬护栏：放下/走到“下一步就能被跳吃”的点的走法降权
        bad = suicide_points(board, list(legal), player)
        if bad and len(bad) < len(legal):
            bi = torch.tensor([encode_move(m) for m in bad], device=device)
            logits = logits.clone()
            logits[bi] = logits[bi] - 4.0        # ≈ ×0.018
    return decode_action(int(logits.argmax().item()))


def play_one(net_b, net_w, dev_b, dev_w, max_plies: int, rng=None, random_opening: int = 0,
             guard_b: bool = False, guard_w: bool = False):
    board = Board(time_limits={Player.black: 10 ** 9, Player.white: 10 ** 9},
                  move_limits={Player.black: 0, Player.white: 0})
    board.stop_clock()
    plies = 0
    while plies < max_plies:
        over, winner = board.is_game_over(check_clock=False)
        if over:
            return winner
        p = board.current_player
        legal = board.get_legal_moves(p)
        if not legal:
            return p.other
        if rng is not None and plies < random_opening:
            # 开局随机化：否则 argmax 策略下每一局都一模一样
            board.do_move(rng.choice(legal))
            plies += 1
            continue
        net, dev = (net_b, dev_b) if p is Player.black else (net_w, dev_w)
        guard = guard_b if p is Player.black else guard_w
        board.do_move(pick(net, dev, board, p, legal, guard))
        plies += 1
    over, winner = board.is_game_over(check_clock=False)
    return winner if over else None


def wilson(wins: float, n: int, z: float = 1.96):
    if n <= 0:
        return 0.0, 0.0
    p = wins / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - m), min(1.0, c + m)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="纯策略网对打（快速棋力筛子）")
    ap.add_argument("--a", required=True, help="模型 A")
    ap.add_argument("--b", required=True, help="模型 B")
    ap.add_argument("--games", type=int, default=200, help="总对局数（会交换黑白各一半）")
    ap.add_argument("--max-plies", type=int, default=200)
    ap.add_argument("--random-opening", type=int, default=4,
                    help="前 N 手随机，制造不同对局（argmax 策略是确定性的，不加这个每局都一样）")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--a-guard", action="store_true",
                    help="给 A 的白方加“不送子”硬护栏（仅作用于 A 执白时）")
    ap.add_argument("--b-guard", action="store_true",
                    help="给 B 的白方加护栏")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device))
    net_a, dev_a = load_net(Path(args.a), device)
    net_b, dev_b = load_net(Path(args.b), device)
    rng = random.Random(args.seed)

    t0 = time.time()
    score_a = 0.0
    wins = losses = draws = 0
    #: 分颜色统计（A 的胜负），因为黑方在本游戏里结构占优，合在一起会骗人
    per_color = {"black": [0, 0, 0], "white": [0, 0, 0]}   # [胜, 负, 和]
    half = args.games // 2
    # 前半：A 执黑；后半：A 执白（消除先后手优势）
    for g in range(args.games):
        if g < half:
            # A 执黑、B 执白：护栏应作用于 B
            winner = play_one(net_a, net_b, dev_a, dev_b, args.max_plies,
                              rng, args.random_opening, False, args.b_guard)
        else:
            # A 执白、B 执黑：护栏作用于 A
            winner = play_one(net_b, net_a, dev_b, dev_a, args.max_plies,
                              rng, args.random_opening, False, args.a_guard)
        if winner is Player.black:
            a_won = g < half
        elif winner is Player.white:
            a_won = g >= half
        else:
            a_won = None
        color = "black" if g < half else "white"
        if a_won is None:
            draws += 1
            score_a += 0.5
            per_color[color][2] += 1
        elif a_won:
            wins += 1
            score_a += 1.0
            per_color[color][0] += 1
        else:
            losses += 1
            per_color[color][1] += 1

    n = args.games
    rate = score_a / max(n, 1)
    lo, hi = wilson(score_a, n)
    elo = 400 * math.log10(max(rate, 1e-4) / max(1 - rate, 1e-4))
    print(f"\nA = {Path(args.a).parent.name}/{Path(args.a).name}")
    print(f"B = {Path(args.b).parent.name}/{Path(args.b).name}")
    print(f"局数 {n}（各执黑白一半）  用时 {time.time() - t0:.1f}s")
    print(f"A: 胜 {wins}  负 {losses}  和 {draws}   得分率 {rate:.3f}  "
          f"95%CI [{lo:.3f}, {hi:.3f}]  相对Elo {elo:+.0f}")
    print(f"\n分颜色（本游戏黑方结构占优，必须分开看）:")
    for color in ("black", "white"):
        w_, l_, d_ = per_color[color]
        total = w_ + l_ + d_
        if total == 0:
            continue
        s = (w_ + 0.5 * d_) / total
        print(f"  A 执{('黑' if color == 'black' else '白')}: "
              f"{w_:3d}胜 {l_:3d}负 {d_:3d}和   得分率 {s:.3f}")
    print(f"\n判据：看「A 执黑」的得分率（能否转化）和「A 执白」的得分率（能否顶住），"
          f"合并的 {rate:.3f} 会被黑方优势抬高，不要单独引用")
    if lo > 0.5:
        print("→ A 明显更强（区间下界 > 0.5）")
    elif hi < 0.5:
        print("→ A 明显更弱（区间上界 < 0.5）")
    else:
        print("→ 分不出差别（区间跨过 0.5），加大局数再看")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

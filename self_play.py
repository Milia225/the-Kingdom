# self_play.py
"""自对弈采样器：用当前的「策略先验 + 价值叶子」下棋，逐手记录 (局面, π_MCTS, z)。

为什么需要它
============
实验要求的两条训练都要求数据来自「网络自己的对局」：

    * 策略网络通过自对弈完成强化学习      -> 需要 on-policy 的 (s, π)
    * 价值网络通过与 MCTS 配合开展自对弈    -> 需要 MCTS 参与的对局的 z

而 SGF 棋谱只有落子序列和胜负，没有记录「当时各走法被搜索分配了多少访问」，
所以拿不到策略目标 π。本文件补的就是这一环。

设计边界（重要）
================
**不修改任何已有模块。** 搜索原语全部从 ai_mcts 复用：

    MCTSNode / prepare_priors / widen_limit / uct_select / rollout / backpropagate

因此 ai_mcts.py 里调参（c_puct、加宽系数、rollout 深度）会自动作用到本采样器，
不会出现「引擎一套、采样器一套」的漂移。本文件只额外做三件事：

    1. 根节点访问数 -> 策略目标 π，并把走法选择改成按 π 采样（带温度退火）；
    2. 根节点先验加 Dirichlet 噪声（自对弈多样性，避免每局都下成一盘棋）；
    3. 每手落盘一份样本，局末写入 z。

用法
====
    # 200 局，每步 0.2 秒，启发式先验 + 价值网络叶子（默认就是这套）
    python self_play.py --games 200 --time-limit 0.2 --out-dir cnn/runs/selfplay/r1

    # 换成策略网络当先验，固定 400 次模拟（不看时间，便于复现）
    python self_play.py --games 20 --sims 400 --prior cnn --value cnn

    # 顺便存 SGF，方便用 cnn/train_value.py 或 GUI 复盘
    python self_play.py --games 50 --save-sgf cnn/runs/selfplay/r1/sgf

产物（out_dir 下）
==================
    games/g0001.npz ...        每局一个压缩数组包（见下）
    manifest.jsonl             每局一行：文件、手数、胜负、结束原因、耗时、模拟数
    summary.json               汇总：结束原因分布、和棋率、平均手数、吞吐

npz 里每个数组
==============
    planes   (T, 6, 9, 5) float32   局面特征（cnn.encoding.encode_board，共 NUM_PLANES=6 个平面）
    mask     (T, 1406)    bool      当时的合法动作掩码
    pi_ptr   (T+1,)       int32     策略目标的稀疏索引（本手起止）
    pi_idx   (nnz,)       int32     π 非零项的动作下标（encode_move）
    pi_val   (nnz,)       float32   π 非零项的概率（和为 1）
    action   (T,)         int32     实际走的动作下标
    player   (T,)         int8      行棋方（0=黑, 1=白）
    ply      (T,)         int16     第几手（从 0 开始）
    visits   (T,)         int32     该手搜索的总模拟次数
    q_root   (T,)         float32   根节点 Q（**行棋方视角**胜率 ∈ [0,1]）
    z_black  scalar       float32   本局结果（黑方视角：+1 胜 / -1 负 / 0 和）
    finished scalar       bool      是否正常分出结果（max_plies 截断时为 False）

z 的统一口径
============
z_black 是黑方视角；训练时按 ``player`` 翻转成行棋方视角：

    z_s2m = z_black if player == 0 else -z_black

和棋（重复判和 / 未完成）都记 0，和 ``cnn/value_model.py`` 的 3 类口径一致。
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gotypes import Player
from goboard_slow import (Board, NO_CAPTURE_PLY_LIMIT, WHITE_CAPTURES_TO_WIN,
                          NO_CAPTURE_IS_WIN)
from cnn.encoding import NUM_ACTIONS, NUM_PLANES, encode_board, encode_move, legal_mask

PLAYER_ID = {Player.black: 0, Player.white: 1}


# ---------------------------------------------------------------- 引擎装配
def build_engine(prior_source: str, value_source: str):
    """按开关装配引擎，返回 (engine, heuristics) 两个模块。

    PRIOR_SOURCE / VALUE_SOURCE 都是「调用时读模块全局」的，
    所以直接改模块属性即可，不需要环境变量、也不需要改源码。
    """
    if prior_source not in ("heuristic", "cnn"):
        raise ValueError(f"--prior 只能是 heuristic / cnn，收到 {prior_source!r}")
    if value_source not in ("heuristic", "cnn"):
        raise ValueError(f"--value 只能是 heuristic / cnn，收到 {value_source!r}")

    import ai_mcts as engine
    import ai_mcts_heuristics as heuristics

    heuristics.PRIOR_SOURCE = prior_source
    engine.VALUE_SOURCE = value_source
    return engine, heuristics


# ---------------------------------------------------------------- 搜索
def _add_root_noise(node, eps: float, alpha: float, rng: random.Random) -> None:
    """在根节点先验上加 Dirichlet 噪声：P = (1-eps)·P + eps·Dir(alpha)。

    只影响本手这一个节点的探索分配，不改任何全局状态。
    """
    moves = list(node.priors.keys())
    if len(moves) < 2 or eps <= 0.0:
        return
    draws = [rng.gammavariate(alpha, 1.0) for _ in moves]
    total = sum(draws)
    if total <= 0.0:
        return
    for move, weight in zip(moves, draws):
        node.priors[move] = ((1.0 - eps) * node.priors.get(move, 0.0)
                             + eps * (weight / total))
    node.untried.sort(key=lambda m: -node.priors.get(m, 0.0))


def search(engine, board, player, time_limit=None, sims=None,
           noise_eps=0.0, noise_alpha=0.3, rng=None):
    """从 board 出发搜索，返回 (根节点, 实际模拟次数)。

    搜索循环与 ai_mcts.mcts_select_move 的循环逐句对应，差别只有三处：
      * 根节点先验加了 Dirichlet 噪声；
      * 不在这里选点（选点在调用方，需要温度）；
      * 返回根节点，供调用方读取访问数分布。
    """
    from ai_common import _fast_clone

    legal = board.get_legal_moves(player)
    root = engine.MCTSNode(player=player, untried=legal)
    if len(legal) <= 1:
        return root, 0

    deadline = None if sims else time.time() + float(time_limit)
    sim_count = 0

    while True:
        node = root
        sim_board = _fast_clone(board)
        path = [node]

        while True:
            if node.untried and len(node.children) < engine.widen_limit(node):
                if node.priors is None:
                    engine.prepare_priors(node, sim_board)
                    if node is root:
                        _add_root_noise(node, noise_eps, noise_alpha, rng)
                move = node.untried.pop(0)
                sim_board.do_move(move)
                child = engine.MCTSNode(
                    player=sim_board.current_player,
                    move=move, parent=node,
                    # 终局封死（与 ai_mcts 同一入口）：判和是**非单调**终局，
                    # 若此处照常给出合法走法，搜索会越过判和继续展开，
                    # 把 0.5 的和棋算成"某一方大优"（实测 0.5 -> 0.884）。
                    untried=engine.child_untried(sim_board),
                    prior=node.priors.get(move, 0.0))
                node.children[move] = child
                node = child
                path.append(node)
                break

            child = engine.uct_select(node)
            if child is None:
                break
            node = child
            path.append(node)
            sim_board.do_move(node.move)

        p_black = engine.rollout(sim_board)
        engine.backpropagate(path, p_black)
        sim_count += 1

        if deadline is not None and time.time() >= deadline:
            break
        if sims and sim_count >= sims:
            break

    return root, sim_count


def policy_target(root, tau: float = 1.0):
    """把根节点访问数变成策略目标，返回 ``[(move, p), ...]``（和为 1）。

    τ=1 时 π ∝ N；τ<1 更尖。只用「已展开的子节点」，
    因为渐进加宽下没展开的走法本来就没有被搜索评价过。
    """
    if not root.children:
        return []
    moves = list(root.children.keys())
    visits = np.array([root.children[m].visits for m in moves], dtype=np.float64)
    if visits.sum() <= 0:
        return []
    if tau and tau > 0:
        weights = np.power(visits, 1.0 / tau)
    else:
        weights = visits
    weights = weights / weights.sum()
    return list(zip(moves, weights.tolist()))


def pick_move(root, tau: float, rng: random.Random, engine):
    """按 τ 选择落子：τ>0 按访问数分布采样，τ<=0 取访问数最多（同量比胜率）。"""
    if not root.children:
        return None
    moves = list(root.children.keys())
    if tau and tau > 0:
        visits = np.array([root.children[m].visits for m in moves],
                          dtype=np.float64)
        if visits.sum() > 0:
            weights = np.power(visits, 1.0 / tau)
            return rng.choices(moves, weights=weights.tolist(), k=1)[0]
    return max(moves, key=lambda m: engine.root_key(root, m))


# ---------------------------------------------------------------- 一局
def play_one(engine, heuristics, game_index: int, args, rng: random.Random):
    """下一整局自对弈，返回 (样本数组字典, 本局统计, SGF 走法序列)。"""
    board = Board(time_limits={Player.black: 10 ** 9, Player.white: 10 ** 9},
                  move_limits={Player.black: 0, Player.white: 0})

    planes, masks, actions, players, plies, visit_counts, q_roots = [], [], [], [], [], [], []
    pi_ptr, pi_idx, pi_val = [0], [], []
    moves_log = []
    sims_per_move = []
    winner = None
    over = False
    t0 = time.time()

    while len(moves_log) < args.max_plies:
        over, winner = board.is_game_over(check_clock=False)
        if over:
            break

        player = board.current_player
        legal = board.get_legal_moves(player)
        if not legal:
            winner = player.other
            over = True
            break

        ply = len(moves_log)

        # 少量随机开局：打破确定性引擎「每局同一盘棋」的退化
        if ply < args.random_opening:
            move = rng.choice(legal)
            root, sims = None, 0
        else:
            tau_play = args.temp if ply < args.temp_moves else 0.0
            root, sims = search(
                engine, board, player,
                time_limit=args.time_limit, sims=args.sims,
                noise_eps=args.noise_eps, noise_alpha=args.noise_alpha, rng=rng)
            move = pick_move(root, tau_play, rng, engine)
            if move is None:                       # 理论上不会发生，兜底
                move = rng.choice(legal)

        # ---- 记录「走之前的局面」与搜索给的策略目标 ----
        planes.append(encode_board(board))
        masks.append(legal_mask(board, player, legal))
        actions.append(encode_move(move))
        players.append(PLAYER_ID[player])
        plies.append(ply)
        visit_counts.append(int(root.visits) if root is not None else 0)
        if root is not None and root.visits:
            q = root.value_sum / root.visits       # 行棋方视角胜率
        else:
            q = 0.5
        q_roots.append(float(q))

        if root is not None and root.children:
            target = policy_target(root, tau=args.target_temp)
        else:
            target = [(move, 1.0)]                 # 随机开局/兜底：one-hot
        for mv, p in target:
            pi_idx.append(encode_move(mv))
            pi_val.append(float(p))
        pi_ptr.append(len(pi_idx))

        sims_per_move.append(sims)
        moves_log.append((player, move))
        board.do_move(move)

    if not over:
        over, winner = board.is_game_over(check_clock=False)

    # ---- 终局结果 -> z（黑方视角）----
    if winner is Player.black:
        z_black, who = 1.0, "black"
        reason = ("captures" if board.white_captured >= WHITE_CAPTURES_TO_WIN
                  else "no_capture_100" if NO_CAPTURE_IS_WIN else "other_black")
    elif winner is Player.white:
        z_black, who = -1.0, "white"
        reason = "black_trapped"
    else:
        z_black = 0.0
        who = "draw"
        reason = ("repetition_draw" if over
                  else "max_plies" if len(moves_log) >= args.max_plies
                  else "unfinished")

    samples = {
        "planes": np.asarray(planes, dtype=np.float32).reshape(
            -1, NUM_PLANES, 9, 5),
        "mask": np.asarray(masks, dtype=bool).reshape(-1, NUM_ACTIONS),
        "pi_ptr": np.asarray(pi_ptr, dtype=np.int32),
        "pi_idx": np.asarray(pi_idx, dtype=np.int32),
        "pi_val": np.asarray(pi_val, dtype=np.float32),
        "action": np.asarray(actions, dtype=np.int32),
        "player": np.asarray(players, dtype=np.int8),
        "ply": np.asarray(plies, dtype=np.int16),
        "visits": np.asarray(visit_counts, dtype=np.int32),
        "q_root": np.asarray(q_roots, dtype=np.float32),
        "z_black": np.float32(z_black),
        "finished": np.bool_(bool(over and reason != "max_plies")),
    }
    info = {
        "game": game_index,
        "plies": len(moves_log),
        "winner": who,
        "reason": reason,
        "finished": bool(over and reason != "max_plies"),
        "seconds": round(time.time() - t0, 2),
        "sims_total": int(sum(sims_per_move)),
        "sims_per_move": round(float(np.mean(sims_per_move)), 1) if sims_per_move else 0.0,
        "z_black": z_black,
        "captured": int(board.white_captured),
        "no_capture_plies": int(board.no_capture_plies),
        "seed": args.seed + game_index,
    }
    return samples, info, moves_log


# ---------------------------------------------------------------- 落盘
def _sgf_text(info, moves_log, args):
    """把一局写成 SGF 文本（只填训练复盘需要的根属性）。"""
    from sgf import SGFGame

    if info["winner"] == "black":
        re_value = "B+11" if info["reason"] == "captures" else "B+100"
    elif info["winner"] == "white":
        re_value = "W+Block"
    else:
        re_value = "0" if info["finished"] else "?"

    record = SGFGame(metadata={
        "AP": ["the-Kingdom-selfplay:1.0"],
        "CA": ["UTF-8"],
        "SZ": ["5:9"],
        "RU": ["国王与大臣棋"],
        "EV": ["自对弈采样"],
        "DT": [time.strftime("%Y-%m-%d")],
        "RE": [re_value],
        "PB": ["selfplay"], "PW": ["selfplay"],
        "GC": [f"自对弈 先验={args.prior} 叶子={args.value} "
               f"手数={info['plies']} 结束={info['reason']} "
               f"种子={info['seed']}"],
    })
    for player, move in moves_log:
        record.add_move(player, move)
    record.set_result(re_value)
    return record.to_sgf()


def run(args) -> Path:
    engine, heuristics = build_engine(args.prior, args.value)
    out_dir = Path(args.out_dir)
    games_dir = out_dir / "games"
    games_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    # ---- 断点续传：已有 manifest 里出现过的局号直接跳过 ----
    done = set()
    if manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        done.add(int(json.loads(line)["game"]))
                    except (ValueError, KeyError):
                        pass
        if done:
            print(f"[resume] 已完成 {len(done)} 局，跳过")

    if args.save_sgf:
        Path(args.save_sgf).mkdir(parents=True, exist_ok=True)

    print(f"引擎: 先验={args.prior}  叶子={args.value}  "
          f"预算={'%gs/手' % args.time_limit if not args.sims else '%d 次/手' % args.sims}")
    if args.value == "cnn":
        import mcts_value_cnn
        print("价值权重:", mcts_value_cnn.resolve_model_path())
    if args.prior == "cnn":
        import mcts_prior_cnn
        print("策略权重:", mcts_prior_cnn.resolve_model_path())
    print(f"温度: 前 {args.temp_moves} 手 τ={args.temp}，之后 τ=0（取访问数最多）；"
          f"根噪声 eps={args.noise_eps} alpha={args.noise_alpha}；"
          f"随机开局 {args.random_opening} 手")
    print(f"输出: {out_dir.resolve()}\n")

    t_start = time.time()
    new_infos = []
    for i in range(1, args.games + 1):
        if i in done:
            continue
        rng = random.Random(args.seed + i)
        samples, info, moves_log = play_one(engine, heuristics, i, args, rng)

        npz_path = games_dir / f"g{i:04d}.npz"
        np.savez_compressed(npz_path, **samples)

        info["file"] = str(npz_path.relative_to(out_dir))
        if args.save_sgf:
            sgf_path = Path(args.save_sgf) / f"g{i:04d}_{info['reason']}.sgf"
            sgf_path.write_text(_sgf_text(info, moves_log, args), encoding="utf-8")
            info["sgf"] = str(sgf_path)

        with manifest_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(info, ensure_ascii=False) + "\n")

        new_infos.append(info)
        elapsed = time.time() - t_start
        per_game = elapsed / max(1, len(new_infos))
        eta = per_game * (args.games - i)
        print(f"[{i:4d}/{args.games}] 手数={info['plies']:3d} "
              f"胜者={info['winner']:<5s} 结束={info['reason']:<15s} "
              f"吃子={info['captured']:2d} 模拟/手={info['sims_per_move']:7.1f} "
              f"{info['seconds']:5.1f}s  ETA {eta/60:5.1f}min", flush=True)

    # ---- 汇总（把历史 manifest 也读进来，续传时统计才完整）----
    all_infos = []
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                all_infos.append(json.loads(line))

    reasons, winners = {}, {}
    for info in all_infos:
        reasons[info["reason"]] = reasons.get(info["reason"], 0) + 1
        # 未分胜负（max_plies 截断）单独记，不要混进和棋，否则 p 值/和棋率都会骗人
        who = info["winner"] if info.get("finished", True) else "unfinished"
        winners[who] = winners.get(who, 0) + 1
    plies = [info["plies"] for info in all_infos]
    total_seconds = sum(info["seconds"] for info in all_infos)
    total_samples = sum(info["plies"] for info in all_infos)

    summary = {
        "config": {
            "games": args.games, "time_limit": args.time_limit, "sims": args.sims,
            "prior": args.prior, "value": args.value,
            "temp": args.temp, "temp_moves": args.temp_moves,
            "target_temp": args.target_temp,
            "noise_eps": args.noise_eps, "noise_alpha": args.noise_alpha,
            "random_opening": args.random_opening,
            "max_plies": args.max_plies, "seed": args.seed,
        },
        "games_done": len(all_infos),
        "positions": total_samples,
        "reasons": reasons,
        "winners": winners,
        "draw_rate": round(reasons.get("repetition_draw", 0)
                            / max(1, len(all_infos) - reasons.get("max_plies", 0)), 4),
        "unfinished": reasons.get("max_plies", 0),
        "avg_plies": round(float(np.mean(plies)), 1) if plies else 0.0,
        "median_plies": float(np.median(plies)) if plies else 0.0,
        "max_plies_seen": max(plies) if plies else 0,
        "total_game_seconds": round(total_seconds, 1),
        "positions_per_second": round(total_samples / total_seconds, 2) if total_seconds else 0.0,
        "manifest": str(manifest_path),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 汇总 ===")
    print(f"局数={summary['games_done']}  局面数={summary['positions']}  "
          f"和棋率={summary['draw_rate']:.1%}（仅统计分出胜负的局）  "
          f"平均手数={summary['avg_plies']}  未终局={summary['unfinished']}")
    print(f"结束原因: {reasons}")
    print(f"胜者分布: {winners}")
    print(f"吞吐: {summary['positions_per_second']} 局面/秒  "
          f"（{summary['total_game_seconds']}s）")
    print(f"汇总文件: {out_dir / 'summary.json'}")
    return out_dir


# ---------------------------------------------------------------- 供训练脚本读取
def load_games(out_dir, drop_unfinished: bool = True, drop_fast: int = 0,
               allow_legacy_planes: bool = True):
    """把 out_dir 下的所有 npz 拼成训练用的平坦数组。

    参数
    ----
    drop_unfinished: 丢掉 max_plies 截断的局（z 不可信）。
    drop_fast: 丢掉「根节点访问数 < drop_fast」的手（搜索太浅，π 噪声大）。
               **策略训练建议用 drop_fast=1**：随机开局的手 visits==0，π 是 one-hot
               的随机走法，当策略目标等于教网络学随机；价值训练可以留着。
    allow_legacy_planes: 允许读取旧的 7 平面样本并自动切片到当前 NUM_PLANES（6）。
               旧样本的平面 6（无吃子手数）会被切掉，可复用于价值训练；
               策略训练必须传 False（旧样本的 π 来自旧规则/旧价值，不再用于策略）。

    新规则（NO_CAPTURE_IS_WIN=False）下，旧 manifest 中 reason == "no_capture_100" 的
    对局（旧规则算黑胜、新规则不算）会被自动过滤，不计入训练样本。

    返回 dict：
        planes (N,NUM_PLANES,9,5) float32 / mask (N,1406) bool
        pi_ptr (N+1,) / pi_idx / pi_val     —— 稀疏策略目标，和为 1
        action / player / ply / visits / q_root
        z       (N,) float32   —— **行棋方视角**的 z（已按 player 翻转）
        game    (N,) int32     —— 每个样本来自第几局
    """
    out_dir = Path(out_dir)
    manifest = out_dir / "manifest.jsonl"
    if not manifest.is_file():
        raise FileNotFoundError(f"找不到 {manifest}")

    infos = [json.loads(line) for line in
             manifest.read_text(encoding="utf-8").splitlines() if line.strip()]

    planes, masks, actions, players, plies, visits, q_roots, zs, games = (
        [], [], [], [], [], [], [], [], [])
    pi_idx, pi_val = [], []
    pi_ptr = [0]

    for info in infos:
        if drop_unfinished and not info.get("finished", True):
            continue
        # 旧规则下的“无吃子 100 手 = 黑胜”对局：新规则下结果标签错误，过滤掉（不重标）。
        if not NO_CAPTURE_IS_WIN and info.get("reason") == "no_capture_100":
            continue
        path = out_dir / info["file"]
        if not path.is_file():
            continue
        with np.load(path) as data:
            keep = data["visits"] >= drop_fast
            if not keep.any():
                continue
            z_black = float(data["z_black"])
            n = int(keep.sum())
            idx = np.flatnonzero(keep)
            planes_i = data["planes"][idx]
            if planes_i.ndim != 4 or planes_i.shape[1] != NUM_PLANES:
                legacy_ch = planes_i.shape[1] if planes_i.ndim == 4 else -1
                if (allow_legacy_planes and NUM_PLANES == 6
                        and legacy_ch == 7):
                    planes_i = planes_i[:, :NUM_PLANES]   # 切掉旧的平面 6（无吃子手数）
                else:
                    raise RuntimeError(
                        f"{path}: 特征平面数 {legacy_ch} 与当前 NUM_PLANES={NUM_PLANES} 不一致"
                        f"（旧 7 平面样本不能用于当前训练：{allow_legacy_planes=}）")
            planes.append(planes_i)
            masks.append(data["mask"][idx])
            actions.append(data["action"][idx])
            players.append(data["player"][idx])
            plies.append(data["ply"][idx])
            visits.append(data["visits"][idx])
            q_roots.append(data["q_root"][idx])
            games.append(np.full(n, info["game"], dtype=np.int32))

            side = data["player"][idx]
            zs.append(np.where(side == 0, z_black, -z_black).astype(np.float32))

            # 稀疏 π：按保留的手重新拼接偏移
            ptr = data["pi_ptr"]
            for k in idx:
                start, end = int(ptr[k]), int(ptr[k + 1])
                pi_idx.append(data["pi_idx"][start:end])
                pi_val.append(data["pi_val"][start:end])
                pi_ptr.append(pi_ptr[-1] + (end - start))

    def _cat(seq, dtype=None):
        if not seq:
            return np.zeros((0,), dtype=dtype)
        return np.concatenate(seq, axis=0).astype(dtype, copy=False) if dtype else np.concatenate(seq, axis=0)

    return {
        "planes": _cat(planes, np.float32),
        "mask": _cat(masks, bool),
        "pi_ptr": np.asarray(pi_ptr, dtype=np.int64),
        "pi_idx": _cat(pi_idx, np.int32),
        "pi_val": _cat(pi_val, np.float32),
        "action": _cat(actions, np.int32),
        "player": _cat(players, np.int8),
        "ply": _cat(plies, np.int16),
        "visits": _cat(visits, np.int32),
        "q_root": _cat(q_roots, np.float32),
        "z": _cat(zs, np.float32),
        "game": _cat(games, np.int32),
    }


# ---------------------------------------------------------------- CLI
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="自对弈采样器：记录 (局面, π_MCTS, z)，供策略/价值网络训练。")
    parser.add_argument("--games", type=int, default=100, help="对局数（默认 100）")
    parser.add_argument("--time-limit", type=float, default=0.2,
                        help="每步思考秒数（默认 0.2）；--sims 优先")
    parser.add_argument("--sims", type=int, default=0,
                        help="每步固定模拟次数；>0 时忽略 --time-limit")
    parser.add_argument("--max-plies", type=int, default=400,
                        help="单局最大手数保护（默认 400）；无吃子 100 手不再判终局后，"
                             "达到该手数仍未分出胜负的对局按 max_plies 记为未完成并丢弃")
    parser.add_argument("--temp", type=float, default=1.0,
                        help="前 --temp-moves 手的采样温度（默认 1.0）")
    parser.add_argument("--temp-moves", type=int, default=12,
                        help="温度退火的手数（默认前 12 手采样，之后取访问数最多）")
    parser.add_argument("--target-temp", type=float, default=1.0,
                        help="策略目标 π 的温度（默认 1.0，即 π ∝ 访问数）")
    parser.add_argument("--noise-eps", type=float, default=0.25,
                        help="根节点 Dirichlet 噪声权重（0 关闭，默认 0.25）")
    parser.add_argument("--noise-alpha", type=float, default=0.3,
                        help="Dirichlet 的 alpha（默认 0.3）")
    parser.add_argument("--random-opening", type=int, default=4,
                        help="前 N 手纯随机（默认 4，制造开局多样性）")
    parser.add_argument("--prior", choices=("heuristic", "cnn"), default="heuristic",
                        help="策略先验来源（默认 heuristic；cnn 用 masked5）")
    parser.add_argument("--value", choices=("heuristic", "cnn"), default="cnn",
                        help="叶子估值来源（默认 cnn，即 value_v2）")
    parser.add_argument("--out-dir", default="cnn/runs/selfplay/run",
                        help="输出目录（默认 cnn/runs/selfplay/run）")
    parser.add_argument("--save-sgf", default=None, metavar="DIR",
                        help="同时保存每局 SGF 到该目录")
    parser.add_argument("--seed", type=int, default=1, help="随机种子（默认 1）")
    args = parser.parse_args(argv)
    if args.games < 1:
        parser.error("--games 必须 >= 1")
    if args.sims < 0 or args.time_limit <= 0:
        parser.error("--sims 不能为负，--time-limit 必须 > 0")
    return args


if __name__ == "__main__":
    run(parse_args())

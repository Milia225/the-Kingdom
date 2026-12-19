"""棋力评估：让 AI 自对弈若干局，统计黑方 / 白方胜率等量化指标。

用法示例：
    # 高级 AI 自对弈 20 局，每步最多思考 0.2 秒
    python evaluate.py --games 20 --time-limit 0.2

    # 高级 AI 执黑 vs 初级 AI 执白，并交换黑白各打一半，比较两个 AI 的棋力
    python evaluate.py --black advanced --white beginner --games 20 --swap

    # 蒙特卡洛 AI vs 高级 AI，输出 JSON 方便存档比较
    python evaluate.py --black mcts --white advanced --games 20 --json result.json

    # 自动跑 advanced / MCTS 的 4 种黑白组合，每局保存 SGF 棋谱
    python evaluate.py --matrix --games 20 --time-limit 1.0

    # 固定尺子：每个 AI 分别执白/执黑挑战“固定深度 3 的 advanced”
    python evaluate.py --ruler --contenders advanced,mcts --games 50

指标说明：
    - 胜率：已分出胜负的局中，黑方 / 白方的胜局占比（旧口径，保持兼容）；
    - 得分率：和棋按 0.5 分折算的得分率，样本少或和棋多时比胜率更稳；
    - 95% CI：Wilson 区间；相对 Elo 由得分率换算（>0 表示黑方更强）；
    - 显著性 p 值：对已分胜负局做“胜率 = 50%”的双侧二项检验；
    - 未决：达到 --max-plies 仍未终局的局数（规则上很少出现，用作保护）；
    - 过程指标：平均 / 中位 / p90 手数，单步耗时 p50/p95/最大值，
      首次吃子手数、最长无吃子间隔，用于判断棋局是“快速被吃穿”
      还是“拖到 100 手规则”；
    - 若指定 --swap，每局交换双方执子，并额外按“AI × 颜色”拆分统计。

棋谱：
    --save-sgf DIR 会把每一局写成 SGF（根属性含黑白 AI、RE 胜负），
    同时生成 games_<黑>_vs_<白>.csv，逐局记录黑 AI、白 AI、胜者、
    手数、耗时、结束原因和对应 SGF 文件名。
    --matrix 未指定 --save-sgf 时默认存入 cleanqipu/ai_eval。
"""

import argparse
import csv
import json
import math
import os
import random
import sys
import time

from gotypes import Player
from goboard_slow import (Board, WHITE_CAPTURES_TO_WIN,
                          NO_CAPTURE_PLY_LIMIT, NO_CAPTURE_IS_WIN)
from agent import select_move
from ai_advanced import advanced_select_move_depth
from matchconfig import MatchConfig, SideConfig, DEEP_SEARCH, MCTS
from sgf import SGFGame

LEVELS = ('beginner', 'advanced', 'mcts')
MATRIX_LEVELS = ('advanced', 'mcts')
#: 固定尺子：始终用 advanced 的固定深度搜索，不受时间波动影响
RULER_LEVEL = 'advanced'
RULER_DEPTH = 3


def _make_selector(level, time_limit):
    """把等级代号包装成 (board, player) -> Move 的选择函数。"""
    return lambda board, player: select_move(
        board, player, level, time_limit=time_limit)


def _ruler_selector(depth=RULER_DEPTH):
    """固定尺子：advanced，固定深度搜索，不用时间截断。"""
    return lambda board, player: advanced_select_move_depth(
        board, player, depth)


def _wilson_interval(wins, n, z=1.96):
    """二项比例的 Wilson 95% 置信区间（wins 允许为半场，用于和棋算 0.5）。"""
    if n <= 0:
        return 0.0, 0.0
    p = wins / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)


def _score_rate(wins, draws, n):
    """把和棋按 0.5 分折算后的得分率，分母为全部已结束对局。"""
    if n <= 0:
        return 0.0
    return (wins + 0.5 * draws) / n


def _elo_from_score(score):
    """得分率 -> 相对 Elo 差（400 * log10(p / (1-p))，两端截断避免发散）。"""
    eps = 1e-4
    p = min(max(score, eps), 1.0 - eps)
    return 400.0 * math.log10(p / (1.0 - p))


def _elo_interval(ci):
    """把得分率的置信区间同步换算成 Elo 区间。"""
    return _elo_from_score(ci[0]), _elo_from_score(ci[1])


def _binom_p_value(wins, n):
    """已分胜负局中“胜率 = 50%”的双侧二项检验 p 值（正态近似）。"""
    if n <= 0:
        return 1.0
    z = (wins - n / 2.0) / math.sqrt(n / 4.0)
    return math.erfc(abs(z) / math.sqrt(2.0))


def _percentile(values, q):
    """线性插值分位数；空列表返回 0。"""
    if not values:
        return 0.0
    data = sorted(values)
    if len(data) == 1:
        return float(data[0])
    pos = (len(data) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(data[lo])
    return data[lo] + (data[hi] - data[lo]) * (pos - lo)


def _finish_reason(board, winner, plies, max_plies):
    """给出一局结束的原因，便于诊断 AI 的行为。"""
    if plies >= max_plies and winner is None:
        return 'max_plies'
    if board.white_captured >= WHITE_CAPTURES_TO_WIN:
        return 'captures'
    if NO_CAPTURE_IS_WIN and board.no_capture_plies >= NO_CAPTURE_PLY_LIMIT:
        return 'no_capture_100'
    if winner is None:
        # 引擎的重复局面判和：同一局面出现到 repeat_limit 次。
        if board.repeat_limit > 0 and \
                board.repeat_count(board.position_key()) >= board.repeat_limit:
            return 'repetition_draw'
        return 'unfinished'
    if winner == Player.white:
        return 'black_trapped'
    return 'other'


def _side_config(level):
    """把评估用的等级代号映射成对局配置里的玩家类型 / 难度。"""
    if level == 'mcts':
        return SideConfig(player_type=MCTS, move_seconds=0)
    difficulty = '初级' if level == 'beginner' else '高级'
    return SideConfig(player_type=DEEP_SEARCH, difficulty=difficulty,
                      move_seconds=0)


def _sgf_result(result):
    """生成棋谱的 RE 属性：B+11 / B+100 / W+Block / 0（和棋）/ ?（未决）。"""
    winner = result['winner']
    if winner is None:
        if result['reason'] in ('max_plies', 'unfinished'):
            return '?'
        return '0'
    if winner == 'black':
        return 'B+11' if result['reason'] == 'captures' else 'B+100'
    return 'W+Block'


def _save_sgf_named(save_dir, stamp, index, black_label, white_label,
                    black_config, white_config, result, note=''):
    """把一局棋保存为 SGF，返回文件名。标签与对局配置分开传入。"""
    os.makedirs(save_dir, exist_ok=True)
    config = MatchConfig(black=black_config, white=white_config)
    record = SGFGame.new_game(config)
    for player, move in result['moves']:
        record.add_move(player, move)

    record.set_result(_sgf_result(result))
    winner = result['winner'] or (
        'draw' if result['reason'] == 'repetition_draw' else 'unfinished')
    record.metadata['EV'] = ['AI 棋力评估自动对弈']
    gc = (f"自动对弈 黑={black_label} 白={white_label} 胜者={winner} "
          f"手数={result['plies']} 结束={result['reason']}")
    if note:
        gc += f' {note}'
    record.metadata['GC'] = [gc]

    tag = winner if winner in ('black', 'white') else result['reason']
    filename = (f"{stamp}_{index:03d}_{black_label}_vs_{white_label}"
                f"_{tag}.sgf")
    record.metadata['GN'] = [filename[:-4]]
    path = os.path.join(save_dir, filename)
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write(record.to_sgf())
    return filename


def _save_sgf(save_dir, stamp, index, black_level, white_level,
              result, time_limit, seed):
    """普通对局：双方都是等级代号。"""
    return _save_sgf_named(
        save_dir, stamp, index, black_level, white_level,
        _side_config(black_level), _side_config(white_level), result,
        note=f'每步限时={time_limit}s 种子={seed}')


def play_one(black_selector, white_selector, max_plies, seed=None,
             random_opening=0):
    """下一整局，返回一局的统计字典。

    black_selector / white_selector 都是 (board, player) -> Move 的函数，
    这样同一套对局循环既能跑普通 AI，也能跑固定深度的“尺子”。
    random_opening: 前 N 手双方在合法走法中随机，用于打破确定性 AI
    在 --swap 下的重复对局（同色每局都走成同一盘棋）。
    """
    if seed is not None:
        random.seed(seed)

    board = Board(time_limits={Player.black: 10 ** 9, Player.white: 10 ** 9},
                  move_limits={Player.black: 0, Player.white: 0})
    selectors = {Player.black: black_selector,
                 Player.white: white_selector}
    start = time.time()
    plies = 0
    winner = None
    moves = []
    move_seconds = []
    first_capture_ply = None
    max_no_capture = 0
    prev_captured = 0

    while plies < max_plies:
        over, winner = board.is_game_over(check_clock=False)
        if over:
            break

        player = board.current_player
        legal = board.get_legal_moves(player)
        if not legal:
            # 正常规则下不会走到这里；作为保护，按无路可走判负。
            winner = player.other
            break

        t0 = time.perf_counter()
        if plies < random_opening:
            move = random.choice(legal)
        else:
            move = selectors[player](board, player)
        move_seconds.append(time.perf_counter() - t0)
        if move is None:
            winner = player.other
            break
        moves.append((player, move))
        board.do_move(move)
        plies += 1

        # 局内过程指标：首次吃子手数、最长无吃子间隔
        if board.white_captured > prev_captured:
            if first_capture_ply is None:
                first_capture_ply = plies
            prev_captured = board.white_captured
        max_no_capture = max(max_no_capture, board.no_capture_plies)

    elapsed = time.time() - start
    if winner is None:
        over, winner = board.is_game_over(check_clock=False)
    reason = _finish_reason(board, winner, plies, max_plies)
    return {
        'winner': None if winner is None else winner.name,
        'plies': plies,
        'seconds': elapsed,
        'captured': board.white_captured,
        'reason': reason,
        'moves': moves,
        # 过程指标：单步耗时与吃子节奏
        'move_seconds': move_seconds,
        'first_capture_ply': first_capture_ply,
        'max_no_capture': max_no_capture,
    }


def _rate(wins, n, draws=0):
    """把胜/和/负折算成多个口径的统计。

    n 为已结束对局数（wins + losses + draws）。同时给出：
      - rate / ci95：只算已分胜负局的胜率（旧口径，保持兼容）；
      - score_rate / score_ci95：和棋算 0.5 分的得分率（样本少时更稳）；
      - elo / elo_ci95：由得分率换算的相对 Elo 差（>0 表示该方更强）。
    """
    decided = max(n - draws, 0)
    wins_ci = _wilson_interval(wins, decided)
    score = _score_rate(wins, draws, n)
    score_ci = _wilson_interval(wins + 0.5 * draws, n)
    return {
        'wins': wins,
        'losses': max(decided - wins, 0),
        'draws': draws,
        'n': n,
        'decided': decided,
        'rate': wins / decided if decided else 0.0,
        'ci95': [wins_ci[0], wins_ci[1]],
        'score_rate': score,
        'score_ci95': [score_ci[0], score_ci[1]],
        'elo': _elo_from_score(score) if n else 0.0,
        'elo_ci95': list(_elo_interval(score_ci)),
    }


def run(black_level, white_level, games, time_limit, max_plies,
        swap=False, base_seed=None, save_dir=None, stamp=None,
        random_opening=0):
    """跑完整评估，返回可序列化的结果字典。

    save_dir: 若指定，每局保存一份 SGF，并写一份本组合的 games_*.csv。
    stamp:    文件名前缀（矩阵模式让 4 个组合共用同一时间戳）。
    random_opening: 每局前 N 手随机，用来打破确定性 AI 的重复对局。
    """
    if save_dir and not stamp:
        stamp = time.strftime('%Y%m%d_%H%M%S')
    black_wins = white_wins = draws = unfinished = 0
    reasons = {}
    total_plies = total_seconds = total_captured = 0
    # 过程指标收集：手数分布、单步耗时分布、吃子节奏
    plies_list = []
    move_seconds = []
    first_captures = []
    max_no_captures = []
    # 按“AI × 执子颜色”统计，swap 时才有独立意义。
    by_side = {}
    game_records = []

    def add_side(level, color, result, is_draw):
        key = f'{level}|{color}'
        entry = by_side.setdefault(
            key, {'level': level, 'color': color, 'wins': 0, 'losses': 0,
                  'draws': 0, 'unfinished': 0})
        if result == color:
            entry['wins'] += 1
        elif result is not None:
            entry['losses'] += 1
        elif is_draw:
            entry['draws'] += 1
        else:
            entry['unfinished'] += 1

    for i in range(games):
        # --swap：偶数局保持配置，奇数局交换黑白，消除先手/角色偏差。
        if swap and i % 2 == 1:
            b_level, w_level = white_level, black_level
        else:
            b_level, w_level = black_level, white_level

        seed = None if base_seed is None else base_seed + i
        result = play_one(_make_selector(b_level, time_limit),
                          _make_selector(w_level, time_limit),
                          max_plies, seed,
                          random_opening=random_opening)
        winner = result['winner']
        if winner is None:
            label = '和棋' if result['reason'] == 'repetition_draw' else '未决'
        else:
            label = winner

        total_plies += result['plies']
        total_seconds += result['seconds']
        total_captured += result['captured']
        reasons[result['reason']] = reasons.get(result['reason'], 0) + 1
        plies_list.append(result['plies'])
        move_seconds.extend(result['move_seconds'])
        max_no_captures.append(result['max_no_capture'])
        if result['first_capture_ply'] is not None:
            first_captures.append(result['first_capture_ply'])

        if winner is None:
            if result['reason'] == 'repetition_draw':
                draws += 1
            else:
                unfinished += 1
        else:
            if winner == 'black':
                black_wins += 1
            else:
                white_wins += 1
        add_side(b_level, 'black', winner,
                 result['reason'] == 'repetition_draw')
        add_side(w_level, 'white', winner,
                 result['reason'] == 'repetition_draw')

        sgf_name = None
        if save_dir:
            sgf_name = _save_sgf(save_dir, stamp, i + 1, b_level, w_level,
                                 result, time_limit, seed)
        game_records.append({
            'game': i + 1,
            'black_ai': b_level,
            'white_ai': w_level,
            'winner': winner or ('draw' if result['reason'] == 'repetition_draw'
                                 else 'unfinished'),
            'plies': result['plies'],
            'seconds': round(result['seconds'], 3),
            'avg_move_seconds': round(
                sum(result['move_seconds']) / len(result['move_seconds']), 4
                ) if result['move_seconds'] else 0.0,
            'max_move_seconds': round(
                max(result['move_seconds']), 4
                ) if result['move_seconds'] else 0.0,
            'captured': result['captured'],
            'first_capture_ply': result['first_capture_ply'],
            'reason': result['reason'],
            'sgf': sgf_name,
        })

        print(f"  第 {i + 1:>3}/{games} 局：胜者={label:<6}"
              f" 手数={result['plies']:>4} "
              f"用时={result['seconds']:>6.1f}s 结束={result['reason']}"
              + (f" 棋谱={sgf_name}" if sgf_name else ""))

    decided = black_wins + white_wins
    finished = decided + draws
    black_rate = _rate(black_wins, finished, draws)
    p_value = _binom_p_value(black_wins, decided)

    summary = {
        'config': {
            'black': black_level,
            'white': white_level,
            'games': games,
            'time_limit': time_limit,
            'max_plies': max_plies,
            'swap': swap,
            'seed': base_seed,
            'random_opening': random_opening,
        },
        'black': black_rate,
        'white': _rate(white_wins, finished, draws),
        'draws': draws,
        'unfinished': unfinished,
        'reasons': reasons,
        'p_value': p_value,
        'avg_plies': total_plies / games if games else 0.0,
        'median_plies': _percentile(plies_list, 0.5),
        'p90_plies': _percentile(plies_list, 0.9),
        'avg_seconds': total_seconds / games if games else 0.0,
        'avg_captured': total_captured / games if games else 0.0,
        'avg_first_capture_ply': (sum(first_captures) / len(first_captures)
                                  if first_captures else 0.0),
        'avg_max_no_capture': (sum(max_no_captures) / len(max_no_captures)
                               if max_no_captures else 0.0),
        'avg_move_seconds': (sum(move_seconds) / len(move_seconds)
                             if move_seconds else 0.0),
        'p50_move_seconds': _percentile(move_seconds, 0.5),
        'p95_move_seconds': _percentile(move_seconds, 0.95),
        'max_move_seconds': max(move_seconds) if move_seconds else 0.0,
        'by_side': {
            key: {
                **entry,
                **_rate(entry['wins'],
                       entry['wins'] + entry['losses'] + entry['draws'],
                       entry['draws']),
            }
            for key, entry in by_side.items()
        },
        'sgf_dir': save_dir,
        'games': game_records,
    }

    if save_dir:
        csv_path = os.path.join(
            save_dir, f'games_{black_level}_vs_{white_level}.csv')
        with open(csv_path, 'w', encoding='utf-8-sig', newline='') as fh:
            writer = csv.DictWriter(fh, fieldnames=[
                'game', 'black_ai', 'white_ai', 'winner', 'plies',
                'seconds', 'avg_move_seconds', 'max_move_seconds',
                'captured', 'first_capture_ply', 'reason', 'sgf',
            ])
            writer.writeheader()
            writer.writerows(game_records)
        summary['csv'] = csv_path
    return summary


def _print_summary(s):
    cfg = s['config']
    print('\n' + '=' * 58)
    print('棋力评估结果')
    print('=' * 58)
    print(f"黑方：{cfg['black']}    白方：{cfg['white']}")
    print(f"局数：{cfg['games']}（交换黑白：{'是' if cfg['swap'] else '否'}，"
          f"每步限时 {cfg['time_limit']}s）")
    print(f"已分胜负：{s['black']['decided']} 局，"
          f"和棋：{s['draws']} 局，未决：{s['unfinished']} 局")
    print()
    if cfg['swap']:
        print('提示：下面的黑/白胜率按执子颜色统计，不代表 AI 强弱；'
              '判断棋力请看“按 AI × 颜色拆分”。')
    for color, label in (('black', '黑棋'), ('white', '白棋')):
        item = s[color]
        lo, hi = item['ci95']
        print(f"{label}胜率：{item['rate'] * 100:6.2f}%"
              f"  （{item['wins']}/{item['decided']}，"
              f"95% CI {lo * 100:.2f}% ~ {hi * 100:.2f}%）")
    elo_lo, elo_hi = s['black']['elo_ci95']
    print(f"得分率（和棋算 0.5）：黑 {s['black']['score_rate'] * 100:6.2f}%"
          f" / 白 {s['white']['score_rate'] * 100:6.2f}%"
          f"    相对 Elo：黑 {s['black']['elo']:+.0f}"
          f"（95% CI {elo_lo:+.0f} ~ {elo_hi:+.0f}）")
    print(f"显著性：p = {s['p_value']:.4f}"
          f"（双侧二项检验，n={s['black']['decided']}）"
          f" → {'差异显著（p<0.05）' if s['p_value'] < 0.05 else '样本不足/差异不显著'}")
    print(f"平均手数：{s['avg_plies']:.1f}"
          f"（中位 {s['median_plies']:.0f}，p90 {s['p90_plies']:.0f}）"
          f"    平均每局耗时：{s['avg_seconds']:.2f}s")
    print(f"单步耗时：平均 {s['avg_move_seconds']:.3f}s"
          f"（p50 {s['p50_move_seconds']:.3f}s，"
          f"p95 {s['p95_move_seconds']:.3f}s，"
          f"最大 {s['max_move_seconds']:.3f}s）")
    print(f"平均黑方吃子：{s['avg_captured']:.2f}"
          f"    平均首次吃子手数：{s['avg_first_capture_ply']:.1f}"
          f"    平均最长无吃子间隔：{s['avg_max_no_capture']:.1f}")
    print(f"结束原因：{s['reasons']}")

    if cfg['swap'] and s['by_side']:
        print('\n按 AI × 执子颜色拆分：')
        for key in sorted(s['by_side']):
            item = s['by_side'][key]
            lo, hi = item['ci95']
            color = '黑' if item['color'] == 'black' else '白'
            print(f"  {item['level']:<9} 执{color}："
                  f"胜 {item['wins']} / 负 {item['losses']}"
                  f" / 和 {item['draws']} / 未决 {item['unfinished']}"
                  f"    胜率 {item['rate'] * 100:6.2f}%"
                  f"（95% CI {lo * 100:.2f}% ~ {hi * 100:.2f}%）"
                  f"    得分率 {item['score_rate'] * 100:6.2f}%"
                  f"    相对 Elo {item['elo']:+.0f}")
    print('=' * 58)


def _aggregate_by_ai(results):
    """把多个组合的 by_side 合并成“AI × 颜色”的总战绩。"""
    agg = {}
    for summary in results:
        for item in summary['by_side'].values():
            key = f"{item['level']}|{item['color']}"
            entry = agg.setdefault(key, {
                'level': item['level'], 'color': item['color'],
                'wins': 0, 'losses': 0, 'draws': 0, 'unfinished': 0,
            })
            for field in ('wins', 'losses', 'draws', 'unfinished'):
                entry[field] += item[field]
    for entry in agg.values():
        entry.update(_rate(entry['wins'],
                           entry['wins'] + entry['losses'] + entry['draws'],
                           entry['draws']))
    return agg


def run_matrix(games, time_limit, max_plies, save_dir=None, base_seed=None,
               random_opening=0):
    """跑 advanced / MCTS 的全部 4 种黑白组合。

    games 是每种组合的局数；save_dir 给定时每局保存 SGF 与 CSV。
    """
    stamp = time.strftime('%Y%m%d_%H%M%S')
    combos = [(b, w) for b in MATRIX_LEVELS for w in MATRIX_LEVELS]
    results = []
    for idx, (black, white) in enumerate(combos, 1):
        print(f"\n[{idx}/{len(combos)}] 黑方={black}  白方={white}")
        results.append(run(
            black, white, games, time_limit, max_plies, swap=False,
            base_seed=base_seed, save_dir=save_dir, stamp=stamp,
            random_opening=random_opening))
    return {
        'config': {
            'mode': 'matrix',
            'levels': list(MATRIX_LEVELS),
            'games_per_combo': games,
            'time_limit': time_limit,
            'max_plies': max_plies,
            'seed': base_seed,
            'random_opening': random_opening,
        },
        'combos': results,
        'by_ai': _aggregate_by_ai(results),
        'sgf_dir': save_dir,
        'stamp': stamp,
    }


def _print_matrix(summary):
    print('\n' + '=' * 70)
    print('AI 棋力矩阵（advanced / MCTS 的全部黑白组合）')
    print('=' * 70)
    print(f"每种组合 {summary['config']['games_per_combo']} 局，"
          f"每步限时 {summary['config']['time_limit']}s")
    print(f"{'黑方 AI':<10}{'白方 AI':<10}{'黑胜':>6}{'白胜':>6}"
          f"{'和棋':>6}{'未决':>6}{'黑胜率':>10}{'白胜率':>10}")
    for item in summary['combos']:
        cfg = item['config']
        print(f"{cfg['black']:<10}{cfg['white']:<10}"
              f"{item['black']['wins']:>6}{item['white']['wins']:>6}"
              f"{item['draws']:>6}{item['unfinished']:>6}"
              f"{item['black']['rate'] * 100:>9.2f}%"
              f"{item['white']['rate'] * 100:>9.2f}%")

    print('\n按 AI 汇总（胜率分母为已分胜负局，和棋/未决不参与）：')
    by_ai = summary['by_ai']
    role_labels = (('black', '执黑'), ('white', '执白'))
    for level in MATRIX_LEVELS:
        for color, role in role_labels:
            item = by_ai.get(f'{level}|{color}')
            if not item:
                continue
            lo, hi = item['ci95']
            print(f"  {level:<9} {role}：胜 {item['wins']:>3} / 负 "
                  f"{item['losses']:>3} / 和 {item['draws']:>2} / 未决 "
                  f"{item['unfinished']:>2}    胜率 {item['rate'] * 100:6.2f}%"
                  f"（95% CI {lo * 100:.2f}% ~ {hi * 100:.2f}%）")
        # 该 AI 不分颜色的总战绩
        wins = losses = draws = 0
        for color, _ in role_labels:
            item = by_ai.get(f'{level}|{color}')
            if item:
                wins += item['wins']
                losses += item['losses']
                draws += item['draws']
        decided = wins + losses
        total = decided + draws
        lo, hi = _wilson_interval(wins, decided)
        score = _score_rate(wins, draws, total)
        print(f"  {level:<9} 合计：胜 {wins:>3} / 负 {losses:>3}"
              f" / 和 {draws:>2}    胜率 "
              f"{wins / decided * 100 if decided else 0:6.2f}%"
              f"（95% CI {lo * 100:.2f}% ~ {hi * 100:.2f}%）"
              f"    得分率 {score * 100:6.2f}%"
              f"    相对 Elo {_elo_from_score(score) if total else 0:+.0f}")

    if summary.get('sgf_dir'):
        print(f"\n棋谱与 CSV 已保存到：{summary['sgf_dir']}")
    print('=' * 70)


def _play_ruler_round(contender, contender_color, games, time_limit,
                      ruler_depth, max_plies, save_dir, stamp, base_seed,
                      random_opening=0):
    """让一个被测 AI 在固定颜色下与尺子打若干局。"""
    contender_sel = _make_selector(contender, time_limit)
    ruler_sel = _ruler_selector(ruler_depth)
    if contender_color == 'white':
        black_sel, white_sel = ruler_sel, contender_sel
        black_label, white_label = 'ruler', contender
        black_cfg = _side_config(RULER_LEVEL)
        white_cfg = _side_config(contender)
    else:
        black_sel, white_sel = contender_sel, ruler_sel
        black_label, white_label = contender, 'ruler'
        black_cfg = _side_config(contender)
        white_cfg = _side_config(RULER_LEVEL)

    wins = losses = draws = unfinished = 0
    rows = []
    color_cn = '白' if contender_color == 'white' else '黑'
    ruler_cn = '黑' if contender_color == 'white' else '白'

    for i in range(games):
        seed = None if base_seed is None else base_seed + i
        result = play_one(black_sel, white_sel, max_plies, seed,
                          random_opening=random_opening)
        winner = result['winner']
        if winner is None:
            if result['reason'] == 'repetition_draw':
                draws += 1
            else:
                unfinished += 1
        elif winner == contender_color:
            wins += 1
        else:
            losses += 1

        sgf = None
        if save_dir:
            note = (f'尺子={RULER_LEVEL} 深度={ruler_depth} '
                    f'每步限时={time_limit}s 种子={seed}')
            sgf = _save_sgf_named(
                save_dir, stamp, i + 1, black_label, white_label,
                black_cfg, white_cfg, result, note)
        if winner is None:
            label = '和棋' if result['reason'] == 'repetition_draw' else '未决'
        else:
            label = winner
        rows.append({
            'game': i + 1,
            'round': 'white' if contender_color == 'white' else 'black',
            'black_ai': black_label,
            'white_ai': white_label,
            'winner': winner or ('draw' if result['reason'] == 'repetition_draw'
                                 else 'unfinished'),
            'plies': result['plies'],
            'seconds': round(result['seconds'], 3),
            'avg_move_seconds': round(
                sum(result['move_seconds']) / len(result['move_seconds']), 4
                ) if result['move_seconds'] else 0.0,
            'captured': result['captured'],
            'first_capture_ply': result['first_capture_ply'],
            'reason': result['reason'],
            'sgf': sgf,
        })
        print(f"  第 {i + 1:>3}/{games} 局：{contender} 执{color_cn} "
              f"vs 尺子执{ruler_cn}  胜者={label} "
              f"手数={result['plies']} 用时={result['seconds']:.1f}s "
              f"结束={result['reason']}" + (f" 棋谱={sgf}" if sgf else ""))

    total = wins + losses + draws
    return {
        'contender': contender,
        'contender_color': contender_color,
        'contender_wins': wins,
        'contender_losses': losses,
        'draws': draws,
        'unfinished': unfinished,
        'games': rows,
        'rate': _rate(wins, wins + losses + draws, draws),
        'draw_rate': draws / total if total else 0.0,
    }


def run_ruler(contenders, games, time_limit, ruler_depth, max_plies,
              save_dir=None, base_seed=None, random_opening=0):
    """固定尺子评估：每个被测 AI 各打执白、执黑两轮。"""
    stamp = time.strftime('%Y%m%d_%H%M%S')
    results = []
    for contender in contenders:
        print(f"\n=== 被测 AI：{contender} ===")
        white = _play_ruler_round(
            contender, 'white', games, time_limit, ruler_depth, max_plies,
            save_dir, stamp, base_seed, random_opening)
        black = _play_ruler_round(
            contender, 'black', games, time_limit, ruler_depth, max_plies,
            save_dir, stamp, base_seed, random_opening)
        expected = (white['rate']['rate'] + black['rate']['rate']) / 2
        results.append({
            'contender': contender,
            'white': white,
            'black': black,
            'expected_score': expected,
            'draw_rate': ((white['draws'] + black['draws']) / (2 * games)
                          if games else 0.0),
        })

    summary = {
        'config': {
            'mode': 'ruler',
            'ruler': RULER_LEVEL,
            'ruler_depth': ruler_depth,
            'games_per_round': games,
            'time_limit': time_limit,
            'max_plies': max_plies,
            'seed': base_seed,
            'random_opening': random_opening,
        },
        'contenders': results,
        'sgf_dir': save_dir,
        'stamp': stamp,
    }

    if save_dir:
        for item in results:
            rows = []
            for color in ('white', 'black'):
                rows.extend(item[color]['games'])
            csv_path = os.path.join(
                save_dir, f"ruler_{item['contender']}.csv")
            with open(csv_path, 'w', encoding='utf-8-sig', newline='') as fh:
                writer = csv.DictWriter(fh, fieldnames=[
                    'round', 'game', 'black_ai', 'white_ai', 'winner',
                    'plies', 'seconds', 'avg_move_seconds', 'captured',
                    'first_capture_ply', 'reason', 'sgf',
                ])
                writer.writeheader()
                writer.writerows(rows)
            item['csv'] = csv_path
    return summary


def _print_ruler(summary):
    cfg = summary['config']
    print('\n' + '=' * 78)
    print('固定尺子棋力表')
    print('=' * 78)
    print(f"尺子：{cfg['ruler']}（固定深度 {cfg['ruler_depth']}）   "
          f"每轮 {cfg['games_per_round']} 局   "
          f"被测 AI 每步限时 {cfg['time_limit']}s")
    print()
    print(f"{'AI':<10}{'执白胜率':>12}{'胜/负/和':>14}"
          f"{'执黑胜率':>12}{'胜/负/和':>14}{'期望得分':>10}{'和棋率':>10}")
    for item in summary['contenders']:
        white, black = item['white'], item['black']
        print(f"{item['contender']:<10}"
              f"{white['rate']['rate'] * 100:>11.2f}%"
              f"{white['contender_wins']:>6}/{white['contender_losses']}"
              f"/{white['draws']:<4}"
              f"{black['rate']['rate'] * 100:>11.2f}%"
              f"{black['contender_wins']:>6}/{black['contender_losses']}"
              f"/{black['draws']:<4}"
              f"{item['expected_score'] * 100:>9.2f}%"
              f"{item['draw_rate'] * 100:>9.2f}%")
    print()
    print('读法：')
    print('  · 执白胜率 = 被测 AI 执白 vs 尺子执黑；'
          '执黑胜率 = 被测 AI 执黑 vs 尺子执白。')
    print('  · 两列胜率的分母都是已分胜负局，和棋单独看最后一列。')
    print('  · 执白一列通常更能分辨棋力；'
          '执黑一列受黑方角色优势影响，容易饱和。')
    print('  · 期望得分 = (执白胜率 + 执黑胜率) / 2，可粗略比较综合水平。')
    if summary.get('sgf_dir'):
        print(f"\n棋谱与 CSV 已保存到：{summary['sgf_dir']}")
    print('=' * 78)


def _write_json(path, data):
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
    print(f"结果已写入 {path}")


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding='utf-8')
        except (AttributeError, OSError):
            pass

    parser = argparse.ArgumentParser(
        description='让 AI 自对弈并统计黑方/白方胜率，用于量化评估棋力。')
    parser.add_argument('--black', default='advanced', choices=LEVELS,
                        help='黑方 AI 等级（默认 advanced）')
    parser.add_argument('--white', default='advanced', choices=LEVELS,
                        help='白方 AI 等级（默认 advanced）')
    parser.add_argument('--games', type=int, default=None,
                        help='对局数（默认：ruler 150，其他 20；'
                             '--matrix 时为每种组合的局数）')
    parser.add_argument('--time-limit', type=float, default=None,
                        help='被测 AI 每步思考秒数（默认：ruler 1.0，其他 0.2）')
    parser.add_argument('--max-plies', type=int, default=2000,
                        help='单局最大手数保护（默认 2000）')
    parser.add_argument('--swap', action='store_true',
                        help='每局交换黑白双方，消除执子偏差')
    parser.add_argument('--matrix', action='store_true',
                        help='自动跑 advanced/MCTS 的全部 4 种黑白组合')
    parser.add_argument('--ruler', action='store_true',
                        help='固定尺子模式：每个 AI 分别执白/执黑挑战同一尺子')
    parser.add_argument('--contenders', default='advanced,mcts',
                        help='--ruler 模式下的被测 AI，逗号分隔'
                             '（默认 advanced,mcts）')
    parser.add_argument('--ruler-depth', type=int, default=RULER_DEPTH,
                        help=f'尺子 advanced 的固定搜索深度'
                             f'（默认 {RULER_DEPTH}）')
    parser.add_argument('--save-sgf', default=None, metavar='DIR',
                        help='保存每局 SGF 与 games_*.csv 的目录；'
                             '--matrix/--ruler 下有默认目录')
    parser.add_argument('--seed', type=int, default=None,
                        help='随机种子，便于复现')
    parser.add_argument('--random-opening', type=int, default=0, metavar='N',
                        help='每局前 N 手随机走子，打破确定性 AI 的重复对局'
                             '（默认 0；建议 4~8）')
    parser.add_argument('--json', default=None,
                        help='把结果写入 JSON 文件')
    args = parser.parse_args(argv)

    games = args.games if args.games is not None else (
        150 if args.ruler else 20)
    time_limit = (args.time_limit if args.time_limit is not None
                  else (1.0 if args.ruler else 0.2))
    if games <= 0:
        parser.error('--games 必须大于 0')

    if args.ruler:
        if args.ruler_depth < 1:
            parser.error('--ruler-depth 必须大于 0')
        contenders = [x.strip() for x in args.contenders.split(',')
                      if x.strip()]
        if not contenders:
            parser.error('--contenders 不能为空')
        bad = [x for x in contenders if x not in LEVELS]
        if bad:
            parser.error(f"未知的被测 AI：{', '.join(bad)}；"
                         f"可选：{', '.join(LEVELS)}")
        save_dir = args.save_sgf
        if save_dir is None:
            save_dir = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                'cleanqipu', 'ai_eval', 'ruler')
        print(f"开始固定尺子评估：尺子={RULER_LEVEL} 固定深度="
              f"{args.ruler_depth}；被测={','.join(contenders)}；"
              f"每轮 {games} 局；被测 AI 每步限时 {time_limit}s；"
              f"棋谱目录 {save_dir}")
        summary = run_ruler(contenders, games, time_limit, args.ruler_depth,
                            args.max_plies, save_dir=save_dir,
                            base_seed=args.seed,
                            random_opening=args.random_opening)
        _print_ruler(summary)
        _write_json(args.json or os.path.join(save_dir, 'ruler_summary.json'),
                    summary)
        return

    if args.matrix:
        save_dir = args.save_sgf
        if save_dir is None:
            save_dir = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                'cleanqipu', 'ai_eval')
        print(f"开始矩阵评估：advanced / MCTS 的 4 种黑白组合，"
              f"每种 {games} 局，每步限时 {time_limit}s，"
              f"棋谱目录 {save_dir}")
        summary = run_matrix(games, time_limit, args.max_plies,
                             save_dir=save_dir, base_seed=args.seed,
                             random_opening=args.random_opening)
        _print_matrix(summary)
        _write_json(args.json or os.path.join(save_dir, 'matrix_summary.json'),
                    summary)
        return

    print(f"开始评估：黑方={args.black} 白方={args.white} "
          f"共 {games} 局，每步限时 {time_limit}s"
          + (f"，棋谱目录 {args.save_sgf}" if args.save_sgf else ""))
    summary = run(args.black, args.white, games, time_limit,
                  args.max_plies, args.swap, args.seed,
                  save_dir=args.save_sgf,
                  random_opening=args.random_opening)
    _print_summary(summary)

    if args.json:
        _write_json(args.json, summary)
    elif args.save_sgf:
        _write_json(os.path.join(args.save_sgf, 'summary.json'), summary)


if __name__ == '__main__':
    main()

# -*- coding: utf-8 -*-
"""诊断 6 局 RE[Draw] 的 MCTS 自对弈棋谱：为何无胜负、无吃子手数为何都停在 80。"""
import io
import os
import sys
from collections import Counter

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import sgf as sgfmod
from gotypes import Player
from goboard_slow import Board

targets = ['棋谱1.sgf', '棋谱5.sgf', '棋谱6.sgf', '棋谱7.sgf', '棋谱9.sgf', '棋谱10.sgf']
print(f'{"文件":12s} {"手数":>4s} {"吃子":>4s} {"末手后无吃子":>10s} '
      f'{"最后一次吃子在手":>10s} {"黑合法":>5s} {"白存子":>5s} {"末局面重复":>6s}')
total = 0
for name in targets:
    path = os.path.join(ROOT, 'qipu', name)
    g = sgfmod.SGFGame.from_sgf(open(path, encoding='utf-8-sig').read())
    b = Board()
    b.stop_clock()
    last_capture = 0
    for i, (p, m, _c) in enumerate(g.moves, 1):
        before = b.white_captured
        b.do_move(m)
        if b.white_captured > before:
            last_capture = i
    black_moves = len(b.get_legal_moves(Player.black))
    key = b.position_key()
    print(f'{name:12s} {len(g.moves):4d} {b.white_captured:4d} '
          f'{b.no_capture_plies:10d} {last_capture:10d} {black_moves:5d} '
          f'{b.white_reserve:5d} {b.repeat_count(key):6d}')
    total += len(g.moves)

print('\n这 6 局总手数:', total)
print('当前引擎判定终局:', b.is_game_over(check_clock=False))

# 尾部 30 手是否在来回倒手（同一局面反复出现）
g = sgfmod.SGFGame.from_sgf(open(os.path.join(ROOT, 'qipu', '棋谱1.sgf'),
                                 encoding='utf-8-sig').read())
b = Board()
b.stop_clock()
seen = Counter()
for i, (p, m, _c) in enumerate(g.moves, 1):
    b.do_move(m)
    seen[b.position_key()] += 1
three = sum(1 for k, v in seen.items() if v >= 3)
print(f'\n棋谱1：全程出现过的局面数 {len(seen)}，其中出现 ≥3 次的局面 {three} 个')
print('最大重复次数:', max(seen.values()))

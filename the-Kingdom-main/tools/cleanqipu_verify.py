# -*- coding: utf-8 -*-
"""复核 D:\\cleanqipu：数量、格式、逐手合法性、清单一致性。"""
import csv
import importlib.util
import io
import os
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
CLEAN = r'D:\cleanqipu'

import sgf as sgfmod
from gotypes import Player
from goboard_slow import Board

_spec = importlib.util.spec_from_file_location(
    'qc', os.path.join(ROOT, 'tools', 'qipu_convert.py'))
qc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qc)
RULES = qc.V2Rules(qc.SPEC_PATH)


def check_59(path):
    g = sgfmod.SGFGame.from_sgf(open(path, encoding='utf-8').read())
    b = Board()
    b.stop_clock()
    for i, (p, m, _c) in enumerate(g.moves, 1):
        if p != b.current_player or m not in b.get_legal_moves(p):
            return f'第{i}手非法', g, b
        b.do_move(m)
    return '合法', g, b


def main():
    top = sorted(f for f in os.listdir(CLEAN) if f.endswith('.sgf'))
    print(f'主目录 5:9 棋谱：{len(top)} 个 -> {top[0]} … {top[-1]}')
    bad = 0
    stats = []
    for f in top:
        st, g, b = check_59(os.path.join(CLEAN, f))
        over, winner = b.is_game_over(check_clock=False)
        if st != '合法':
            bad += 1
            print(f'  [X] {f}: {st}')
        stats.append((f, len(g.moves), g.metadata.get('RE', ['?'])[0],
                      g.metadata.get('PB', ['?'])[0], g.metadata.get('PW', ['?'])[0],
                      b.white_captured, b.get_legal_moves(Player.black) == []))
    print(f'  合法 {len(top) - bad}/{len(top)}；总手数 {sum(s[1] for s in stats)}')
    from collections import Counter
    print('  RE 分布:', dict(Counter(s[2] for s in stats)))
    print('  黑方:', dict(Counter(s[3] for s in stats)))
    print('  白方:', dict(Counter(s[4] for s in stats)))

    v2dir = os.path.join(CLEAN, '_v2编号格式')
    v2files = sorted(f for f in os.listdir(v2dir) if f.endswith('.sgf'))
    v2bad = 0
    for f in v2files:
        _m, moves, iss = qc.conv_v2(qc.read_nodes(os.path.join(v2dir, f)), RULES)
        b = RULES.new_board()
        ok = not iss
        for i, (p, mv, cps, _x) in enumerate(moves, 1):
            if p != b['turn'] or mv not in RULES.legal_moves(b):
                ok = False
                break
            killed = RULES.apply(b, mv)
            if sorted(cps) != sorted(killed):
                ok = False
                break
        if not ok:
            v2bad += 1
            print(f'  [X] v2 {f}')
    print(f'_v2编号格式：{len(v2files)} 个，合法 {len(v2files) - v2bad}/{len(v2files)}')

    for sub in ('_原始', '_剔除'):
        fs = [f for f in os.listdir(os.path.join(CLEAN, sub)) if f.endswith('.sgf')]
        print(f'{sub}：{len(fs)} 个 sgf')

    rows = list(csv.DictReader(open(os.path.join(CLEAN, '清单.csv'),
                                    encoding='utf-8-sig')))
    print(f'清单.csv：{len(rows)} 行，保留 {sum(1 for r in rows if r["结论"] == "保留")} 局，'
          f'剔除 {sum(1 for r in rows if r["结论"] == "剔除")} 局')
    num = [r['清洗后编号'] for r in rows if r['清洗后编号']]
    print('  保留编号连续:', num == [f'{i:03d}' for i in range(1, len(num) + 1)])
    for f in ('清洗报告.md', '清单.csv'):
        print(f'  {f}: {"有" if os.path.exists(os.path.join(CLEAN, f)) else "缺"}')

    print('\n=== 保留局一览 ===')
    for s in stats:
        end = ('黑吃满11子' if s[5] >= 11 else
               ('白困毙黑方' if s[6] else '黑胜(100手无吃子)'))
        print(f'  {s[0]}  {s[1]:3d} 手  RE={s[2]:8s} {s[3]} vs {s[4]}  实测={end}')


if __name__ == '__main__':
    main()

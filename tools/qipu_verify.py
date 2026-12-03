# -*- coding: utf-8 -*-
"""独立复核两套输出：
   qipu_unified/*.sgf  —— 用项目 sgf.py 解析 + goboard_slow.Board 逐手重放
   qipu_v2/*.sgf       —— 用 棋谱格式说明.json 推导的 v2 引擎逐手重放（含 CP 校验）
"""
import importlib.util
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

spec = importlib.util.spec_from_file_location(
    'qc', os.path.join(ROOT, 'tools', 'qipu_convert.py'))
qc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qc)
rules = qc.V2Rules(qc.SPEC_PATH)


def check_unified(path):
    g = sgfmod.SGFGame.from_sgf(open(path, encoding='utf-8').read())
    b = Board()
    b.stop_clock()
    for i, (player, move, _c) in enumerate(g.moves, 1):
        if player != b.current_player:
            return f'第{i}手行棋方不符', len(g.moves)
        if move not in b.get_legal_moves(player):
            return f'第{i}手非法', len(g.moves)
        b.do_move(move)
    return '合法', len(g.moves)


def check_v2(path):
    nodes = qc.read_nodes(path)
    _meta, moves, issues = qc.conv_v2(nodes, rules)
    if issues:
        return '; '.join(issues), len(moves)
    b = rules.new_board()
    for i, (player, mv, cps, idx) in enumerate(moves, 1):
        if player != b['turn']:
            return f'第{i}手行棋方不符', len(moves)
        if mv not in rules.legal_moves(b):
            return f'第{i}手非法', len(moves)
        killed = rules.apply(b, mv)
        if sorted(cps) != sorted(killed):
            return f'第{i}手 CP 不符', len(moves)
    return '合法', len(moves)


def run(dirname, checker):
    d = os.path.join(ROOT, dirname)
    files = sorted(f for f in os.listdir(d) if f.lower().endswith('.sgf'))
    bad, total = [], 0
    re_dist = Counter()
    for f in files:
        st, n = checker(os.path.join(d, f))
        total += n
        if st != '合法':
            bad.append((f, st))
        if dirname == 'qipu_unified':
            try:
                re_dist[sgfmod.SGFGame.from_sgf(
                    open(os.path.join(d, f), encoding='utf-8').read()).result] += 1
            except Exception:
                re_dist['解析失败'] += 1
    print(f'{dirname}: {len(files)} 个文件，{total} 手，合法 {len(files) - len(bad)}/{len(files)}')
    for f, st in bad:
        print(f'  ❌ {f}: {st}')
    if re_dist:
        print('   RE 分布:', dict(re_dist))
    return len(bad) == 0


if __name__ == '__main__':
    ok1 = run('qipu_unified', check_unified)
    ok2 = run('qipu_v2', check_v2)
    print('\n全部通过:', ok1 and ok2)

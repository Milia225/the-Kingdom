# -*- coding: utf-8 -*-
"""把 qipubeforeclean 的 C 家族（4 局）与 G 家族（10 局）追加进 cleanqipu。

铁律：
  · 只新建 040-053.sgf；目标存在即报错退出；不覆盖、不删除、不新建目录；
  · 不动 001-039，运行前后比对它们的 MD5。

修正内容：
  · C 家族：RE[W+T]  ->  RE[W+Block]（实测：白方困毙黑方），旧值留 REORIG
  · G 家族：W+TRAP     ->  W+Block（3 局，实测白困毙），B+11 的 7 局保持
  · G 家族落子误判：统一改写为工程写法（补子 W[单点]，走子 B/W[起点][终点]）

用法：python tools\\import_cg.py            # 预览
      python tools\\import_cg.py --apply    # 写入
"""
import hashlib
import io
import json
import os
import re
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
ROOT = r'D:\PycharmProjects\Kingdom_main\the-Kingdom-main'
sys.path.insert(0, ROOT)
SRC = r'D:\qipubeforeclean'
CLEAN = r'D:\cleanqipu'

import importlib.util
import sgf as sgfmod
from gotypes import Player, Move
from goboard_slow import Board, VALID_POINTS

_spec = importlib.util.spec_from_file_location('qc', os.path.join(ROOT, 'tools', 'qipu_convert.py'))
qc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qc)
V2 = qc.V2Rules(qc.SPEC_PATH).index_to_point

C_FILES = ['group5_game01.sgf', 'group5_game03.sgf', 'group5_game05.sgf', 'group5_game09.sgf']
G_FILES = ['M_game_%02d_%s.txt' % (i, s) for i, s in enumerate([
    'g01_KM_20261124_234416_813437_20f1cc', 'g02_KM_20261124_234426_355429_9e25ed',
    'g03_KM_20261124_234435_823466_21ef6a', 'g04_KM_20261124_234439_805665_abfd9f',
    'g05_KM_20261124_234446_984058_1e08ac', 'g06_KM_20261124_234452_415977_293a14',
    'g07_KM_20261124_234501_676854_dbb6eb', 'g08_KM_20261124_234511_810942_cbe4fc',
    'g09_KM_20261124_234531_272828_8750ef', 'g10_KM_20261124_234535_496934_788f20',
], 1)]


def body_nodes(text):
    nodes = []
    for chunk in re.split(r';', text):
        chunk = chunk.strip().lstrip('(')
        if not chunk or ']' not in chunk:
            continue
        props = {}
        for m in re.finditer(r'([A-Z]+)((?:\[[^\]]*\])+)', chunk):
            props[m.group(1)] = re.findall(r'\[([^\]]*)\]', m.group(2))
        if props:
            nodes.append(props)
    return nodes


def read_doc(path):
    nodes = body_nodes(open(path, encoding='utf-8-sig').read())
    return nodes[0], nodes[1:]


def dec_c(path):
    g = sgfmod.SGFGame.from_sgf(open(path, encoding='utf-8-sig').read())
    return [(p, m) for p, m, _c in g.moves], g.metadata, len(g.moves)


def dec_g(path):
    root, rest = read_doc(path)
    out = []
    for nd in rest:
        for side in ('B', 'W'):
            if side not in nd:
                continue
            to = sgfmod.sgf_to_point(nd[side][0])
            kind = (nd.get('AK') or [''])[0].lower()
            fr = V2[int(nd['FR'][0])] if nd.get('FR') and nd['FR'][0] else None
            player = Player.black if side == 'B' else Player.white
            out.append((player, Move(place=to) if (kind == 'place' or fr is None)
                        else Move(fr, to)))
    return out, root, len(out)


def actual_result(b):
    if b.white_captured >= 11:
        return 'B+11'
    if not b.get_legal_moves(Player.black):
        return 'W+Block'
    if b.no_capture_plies >= 100:
        return 'B+100'
    return '未终局'


def replay(moves):
    b = Board()
    b.stop_clock()
    bad = []
    for i, (p, m) in enumerate(moves, 1):
        if p != b.current_player:
            bad.append(f'第{i}手行棋方不符')
            break
        if m not in b.get_legal_moves(p):
            bad.append(f'第{i}手非法')
            break
        b.do_move(m)
    return b, bad


def build(fname, no, dt, pb, pw, re_val, re_orig, moves, src_rel, fam, orig):
    head = [('AP', 'the-Kingdom:1.0'), ('CA', 'UTF-8'), ('GM', '1000'),
            ('SZ', '5:9'), ('GN', no), ('DT', dt),
            ('EV', '国王与大臣棋（cleanqipu 清洗库）'),
            ('PB', pb), ('PW', pw), ('RE', re_val),
            ('SRC', src_rel), ('FMT', fam), ('RU', 'king-minister-37-v2'),
            ('ORIG', orig)]
    if re_orig:
        head.append(('REORIG', re_orig))
    out = ['(', ';' + ''.join(f'{k}[{sgfmod._escape(str(v))}]'
                              for k, v in head if v != '')]
    out.append('C[cleanqipu 追加：格式与工程一致；RE 按重放实测修正。]')
    for p, m in moves:
        side = 'B' if p == Player.black else 'W'
        if m.is_placement:
            out.append(f';{side}[{sgfmod.point_to_sgf(m.place)}]')
        else:
            out.append(f';{side}[{sgfmod.point_to_sgf(m.start)}]'
                       f'[{sgfmod.point_to_sgf(m.end)}]')
    out.append(')')
    return fname, '\n'.join(out) + '\n'


def main():
    apply = '--apply' in sys.argv
    plan = []
    no = 40

    for f in C_FILES:
        path = os.path.join(SRC, f)
        moves, meta, n = dec_c(path)
        b, bad = replay(moves)
        act = actual_result(b)
        assert not bad, (f, bad)
        assert act == 'W+Block', (f, act)
        plan.append({'src': path, 'rel': 'qipubeforeclean/' + f, 'family': 'group5',
                     'orig': os.path.splitext(f)[0], 'dt': meta.get('DT', [''])[0],
                     'pb': meta.get('PB', ['?'])[0], 'pw': meta.get('PW', ['?'])[0],
                     're': act, 're_prev': meta.get('RE', [''])[0] if act != meta.get('RE', [''])[0] else '',
                     'moves': moves, 'n': n, 'no': f'{no:03d}'})
        no += 1

    for f in G_FILES:
        path = os.path.join(SRC, f)
        moves, root, n = dec_g(path)
        b, bad = replay(moves)
        act = actual_result(b)
        assert not bad, (f, bad)
        assert act in ('B+11', 'W+Block'), (f, act)
        old = root.get('RE', ['?'])[0]
        plan.append({'src': path, 'rel': 'qipubeforeclean/' + f, 'family': 'M',
                     'orig': os.path.splitext(f)[0], 'dt': root.get('DT', [''])[0],
                     'pb': root.get('PB', ['?'])[0], 'pw': root.get('PW', ['?'])[0],
                     're': act, 're_prev': old if old != act else '',
                     'moves': moves, 'n': n, 'no': f'{no:03d}'})
        no += 1

    print(f'{"编号":5s} {"来源":52s} {"手数":>4s} {"原RE":9s} {"写入RE":9s}')
    for p in plan:
        dst = os.path.join(CLEAN, p['no'] + '.sgf')
        if os.path.exists(dst):
            raise SystemExit(f'编号已存在，拒绝覆盖：{dst}')
        print(f'{p["no"]:5s} {p["orig"]:52s} {p["n"]:4d} {p["re_prev"] or "-":9s} {p["re"]:9s}')

    if not apply:
        print('\n预览完成，未写入。加 --apply 执行。')
        return

    before = {}
    for f in os.listdir(CLEAN):
        if f.endswith('.sgf'):
            before[f] = hashlib.md5(open(os.path.join(CLEAN, f), 'rb').read()).hexdigest()

    written = []
    for p in plan:
        dst = os.path.join(CLEAN, p['no'] + '.sgf')
        if os.path.exists(dst):
            raise SystemExit(f'编号已存在，拒绝覆盖：{dst}')
        fname, text = build(os.path.basename(dst), p['no'], p['dt'], p['pb'], p['pw'],
                            p['re'], p['re_prev'], p['moves'], p['rel'],
                            p['family'], p['orig'])
        with open(dst, 'x', encoding='utf-8', newline='\n') as fh:   # 'x' 模式：存在即失败
            fh.write(text)
        written.append(dst)

    # 写后校验：工程 sgf.py 读入 -> 走法逐手一致 -> 重放合法 -> 终局与 RE 相符
    print('\n--- 写后校验 ---')
    ok = True
    for p, dst in zip(plan, written):
        g = sgfmod.SGFGame.from_sgf(open(dst, encoding='utf-8').read())
        same = [(a, b) for a, b, _c in g.moves] == p['moves']
        b, bad = replay([(a, m) for a, m, _c in g.moves])
        act = actual_result(b)
        good = same and not bad and act == p['re']
        ok &= good
        print(f'{os.path.basename(dst)}  手数{len(g.moves):4d}  走法一致={same}  '
              f'非法={bad or "无"}  实测={act}  RE={g.result}  {"OK" if good else "FAIL"}')

    after = {}
    for f in os.listdir(CLEAN):
        if f.endswith('.sgf'):
            after[f] = hashlib.md5(open(os.path.join(CLEAN, f), 'rb').read()).hexdigest()
    changed = [f for f in before if after.get(f) != before[f]]
    print(f'\n写入 {len(written)} 个新文件；原有 {len(before)} 个编号文件改动：{len(changed)} 个'
          f'{"（未动任何旧棋谱）" if not changed else changed}')
    print('全部通过:', ok and not changed)


if __name__ == '__main__':
    main()

# -*- coding: utf-8 -*-
"""审核 D:\\qipubeforeclean 全部棋谱家族（只读）。

四项审核：
  1) 走子是否符合本工程 goboard_slow 规则
  2) 胜负判断原因是否正确（RE vs 重放终局）
  3) 是否存在无走子手数 / 手数上限
  4) 走法表达是否与现有 sgf.py 一致（能否读入、语义是否等价）
"""
import io
import os
import re
import sys
from collections import Counter

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
ROOT = r'D:\PycharmProjects\Kingdom_main\the-Kingdom-main'
sys.path.insert(0, ROOT)
BASE = r'D:\qipubeforeclean'

import importlib.util
import sgf as sgfmod
from gotypes import Player, Point, Move
from goboard_slow import Board, VALID_POINTS

_spec = importlib.util.spec_from_file_location('qc', os.path.join(ROOT, 'tools', 'qipu_convert.py'))
qc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qc)
RULES = qc.V2Rules(qc.SPEC_PATH)

P = sgfmod.sgf_to_point
V2 = RULES.index_to_point                     # 37 点编号 -> Point（棋谱格式说明的编号）
GEI = {i: p for i, p in enumerate(sorted(VALID_POINTS))}   # 行优先 37 点序号 -> Point


def body_nodes(text):
    """按 SGF 节点切分（对 .txt 也适用）。"""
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


# ---------------------------------------------------------------- 各家族解码
def dec_auto(path):
    _m, moves, _i = qc.conv_auto(qc.read_nodes(path))
    return [(p, m) for p, m, _c, _x in moves]


def dec_group5(path):
    _m, moves, _i = qc.conv_letter(qc.read_nodes(path))
    return [(p, m) for p, m, _c, _x in moves]


def dec_group01(path):
    nodes = body_nodes(open(path, encoding='utf-8-sig').read())
    out = []
    for nd in nodes:
        if 'B' in nd:
            to = P(nd['B'][0])
            fr = P(nd['SR'][0]) if nd.get('SR') and nd['SR'][0] else None
            out.append((Player.black, Move(fr, to) if fr else Move(place=to)))
        elif 'W' in nd:
            to = P(nd['W'][0])
            fr = P(nd['SR'][0]) if nd.get('SR') and nd['SR'][0] else None
            out.append((Player.white, Move(fr, to) if fr else Move(place=to)))
    return out


def dec_newfolder(path):
    nodes = body_nodes(open(path, encoding='utf-8-sig').read())
    out = []
    for nd in nodes:
        if 'B' in nd:
            to = P(nd['B'][0])
            fr = P(nd['XS'][0]) if nd.get('XS') and nd['XS'][0] else None
            out.append((Player.black, Move(fr, to) if fr else Move(place=to)))
        elif 'W' in nd:
            to = P(nd['W'][0])
            kind = (nd.get('XT') or [''])[0].upper()
            fr = P(nd['XS'][0]) if kind == 'MOVE' and nd.get('XS') else None
            out.append((Player.white, Move(fr, to) if fr else Move(place=to)))
    return out


def dec_g5(path):
    """B[目标字母]F[起点编号] / W[] 空着"""
    nodes = body_nodes(open(path, encoding='utf-8-sig').read())
    out = []
    for nd in nodes:
        if 'B' in nd:
            to = P(nd['B'][0])
            fr = V2.get(int(nd['F'][0])) if nd.get('F') and nd['F'][0] else None
            out.append((Player.black, Move(fr, to) if fr else Move(place=to)))
        elif 'W' in nd:
            v = (nd['W'] or [''])[0]
            if len(v) == 2:
                out.append((Player.white, Move(place=P(v))))
            else:
                out.append((Player.white, 'PASS'))
    return out


def dec_ge(path):
    nodes = body_nodes(open(path, encoding='utf-8-sig').read())
    out = []
    for nd in nodes:
        if 'B' in nd:
            parts = nd['B'][0].split(':')
            if parts[0] == 'J' and len(parts) == 4:
                out.append((Player.black,
                            Move(GEI[int(parts[1])], GEI[int(parts[2])])))
            elif parts[0] == 'S' and len(parts) == 3:
                out.append((Player.black,
                            Move(GEI[int(parts[1])], GEI[int(parts[2])])))
            else:
                out.append((Player.black, 'BAD:' + nd['B'][0]))
        elif 'W' in nd:
            parts = nd['W'][0].split(':')
            if parts[0] == 'P':
                out.append((Player.white, Move(place=GEI[int(parts[1])])))
            elif parts[0] == 'S':
                out.append((Player.white,
                            Move(GEI[int(parts[1])], GEI[int(parts[2])])))
            else:
                out.append((Player.white, 'BAD:' + nd['W'][0]))
    return out


def dec_m(path):
    """B[目标]AK[..]FR[起点编号] / W[目标]AK[place]"""
    nodes = body_nodes(open(path, encoding='utf-8-sig').read())
    out = []
    for nd in nodes:
        for side in ('B', 'W'):
            if side not in nd:
                continue
            to = P(nd[side][0])
            kind = (nd.get('AK') or [''])[0].lower()
            fr = V2.get(int(nd['FR'][0])) if nd.get('FR') and nd['FR'][0] else None
            if kind == 'place' or (fr is None and side == 'W'):
                out.append((Player.black if side == 'B' else Player.white,
                            Move(place=to)))
            else:
                out.append((Player.black if side == 'B' else Player.white,
                            Move(fr, to) if fr else Move(place=to)))
    return out


FAMS = [
    ('A  auto_*.sgf', 'auto_', dec_auto, '.sgf', 'B[目标]FR[起点] / WH[落点]，SZ[37]'),
    ('B  group01_game_*.sgf', 'group01_game', dec_group01, '.sgf',
     'B[目标]SR[起点]CP[被吃] / W[落点]，SZ[5:9]'),
    ('C  group5_game*.sgf', 'group5_game', dec_group5, '.sgf',
     'B[起点][终点] / W[落点]，SZ[5:9]（与工程同写法）'),
    ('D  G5\\G5_*.sgf', 'G5_', dec_g5, '.sgf',
     'B[目标]F[起点编号] / W[] 空着（无白方落子）'),
    ('E  新建文件夹\\国王与大臣棋棋谱*.sgf', '国王与大臣棋棋谱', dec_newfolder, '.sgf',
     'B[目标]XT[类型]XS[起点]XE[被吃] / W[落点]XT[PLACE]'),
    ('F  棋谱\\GE_*.sgf', 'GE_', dec_ge, '.sgf',
     'B[J:起:终:吃] / W[P:点]，纯自定义，SZ[37]'),
    ('G  M_game_*.txt', 'M_game_', dec_m, '.txt',
     'B[目标]AK[capture/move]FR[起点编号] / W[落点]AK[place]，SZ[9]'),
]


def files_of(prefix, ext):
    out = []
    for dirpath, _d, names in os.walk(BASE):
        for n in names:
            if n.startswith(prefix) and n.lower().endswith(ext):
                out.append(os.path.join(dirpath, n))
    return sorted(out)


def audit(path, dec):
    b = Board()
    b.stop_clock()
    moves = dec(path)
    illegal, passes = [], 0
    for k, (player, mv) in enumerate(moves, 1):
        if mv == 'PASS':
            passes += 1
            if player != b.current_player:
                illegal.append(f'第{k}手 空着但行棋方不符')
                break
            b.current_player = b.current_player.other
            continue
        if not isinstance(mv, Move):
            illegal.append(f'第{k}手 无法解析 {mv}')
            break
        if player != b.current_player:
            illegal.append(f'第{k}手 行棋方不符（应为 {b.current_player.name}）')
            break
        if mv not in b.get_legal_moves(player):
            illegal.append(f'第{k}手 非法 {mv}')
            break
        b.do_move(mv)
    if b.white_captured >= 11:
        actual = 'B+11'
    elif not b.get_legal_moves(Player.black):
        actual = 'W+Block'
    elif b.no_capture_plies >= 100:
        actual = 'B+100'
    else:
        actual = '未终局'
    return moves, illegal[:2], passes, b, actual


def project_check(path, moves):
    """工程 sgf.py 读进来后，语义是否等价。"""
    try:
        g = sgfmod.SGFGame.from_sgf(open(path, encoding='utf-8-sig').read())
    except Exception as e:
        return '不可读（' + str(e).split(':', 1)[-1].strip()[:24] + '）'
    real = [m for _p, m in moves if isinstance(m, Move)]
    if len(g.moves) != len(real):
        return f'可读但手数不符（{len(g.moves)} vs {len(real)}）'
    real_place = sum(1 for m in real if m.is_placement)
    parsed_place = sum(1 for _p, m, _c in g.moves if m.is_placement)
    if parsed_place != real_place:
        return f'可读但语义错（{parsed_place} 手被当成“落子”，实际补子 {real_place} 手）'
    if all(g.moves[i][1] == real[i] for i in range(len(real))):
        return '完全一致'
    return '可读但走法含义不同'


def main():
    overall = []
    for label, prefix, dec, ext, note in FAMS:
        fs = files_of(prefix, ext)
        rows = []
        for f in fs:
            try:
                moves, illegal, passes, b, actual = audit(f, dec)
                rows.append({
                    'file': os.path.basename(f), 'n': len(moves), 'passes': passes,
                    'illegal': illegal, 'cap': b.white_captured,
                    'nocap': b.no_capture_plies,
                    'blacklegal': len(b.get_legal_moves(Player.black)),
                    're': sgfmod.SGFGame.from_sgf(open(f, encoding='utf-8-sig').read()).result
                    if ext == '.txt' else (body_nodes(open(f, encoding='utf-8-sig').read())[0].get('RE', ['?'])[0]),
                    'actual': actual, 'sem': project_check(f, moves),
                })
            except Exception as e:
                rows.append({'file': os.path.basename(f), 'n': 0, 'passes': 0,
                             'illegal': [f'解码失败 {str(e)[:40]}'], 'cap': 0, 'nocap': 0,
                             'blacklegal': 0, 're': '?', 'actual': '?', 'sem': '不可读'})
        print('=' * 104)
        print(f'{label}   共 {len(rows)} 局   写法：{note}')
        print(f'{"文件":30s} {"手数":>4s} {"空着":>3s} {"吃子":>3s} {"无吃子":>4s} '
              f'{"RE":9s} {"实测":9s} 工程读入语义')
        for r in rows:
            print(f'{r["file"]:30s} {r["n"]:4d} {r["passes"]:3d} {r["cap"]:3d} '
                  f'{r["nocap"]:4d} {r["re"]:9s} {r["actual"]:9s} {r["sem"]}')
        bad = [r for r in rows if r['illegal']]
        re_ok = sum(1 for r in rows if r['re'] == r['actual'])
        print(f'-- 非法走法：{len(bad)}/{len(rows)}' +
              ('' if not bad else f'；例 {bad[0]["file"]}: {bad[0]["illegal"][0]}'))
        print(f'-- RE 与实测一致：{re_ok}/{len(rows)}   RE={dict(Counter(r["re"] for r in rows))}'
              f'   实测={dict(Counter(r["actual"] for r in rows))}')
        print(f'-- 末手无吃子手数：{dict(Counter(r["nocap"] for r in rows))}'
              f'   手数区间：{min(r["n"] for r in rows)}~{max(r["n"] for r in rows)}')
        print(f'-- 工程读入语义：{dict(Counter(r["sem"] for r in rows))}')
        print()
        overall.append((label, len(rows), len(bad), re_ok, rows))

    print('=' * 104)
    print(f'{"家族":34s} {"局数":>4s} {"非法局":>5s} {"RE错":>5s} {"手数上限":16s} {"格式一致":>8s}')
    for label, n, bad, re_ok, rows in overall:
        print(f'{label:34s} {n:4d} {bad:5d} {n - re_ok:5d}')


if __name__ == '__main__':
    main()

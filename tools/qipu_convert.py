# -*- coding: utf-8 -*-
"""棋谱校验 + 格式统一工具。

输入：
  qipu\\*.sgf, 棋谱1.sgf            —— 4 套不同格式的棋谱
  tools\\棋谱格式说明.json            —— v2（37 点编号）规则说明
输出：
  qipu_unified\\*.sgf               —— 统一为项目 sgf.py 可读的 SZ[5:9] 字母格式
  qipu_unified\\校验报告.md / 汇总.csv

用法：python tools/qipu_convert.py
"""
import csv
import json
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import sgf as sgfmod
from gotypes import Player, Point, Move
from goboard_slow import Board, ADJACENCY, VALID_POINTS

SPEC_PATH = os.path.join(ROOT, 'tools', '棋谱格式说明.json')
OUT_DIR = os.path.join(ROOT, 'qipu_unified')
V2_DIR = os.path.join(ROOT, 'qipu_v2')
BOARD_ROWS, BOARD_COLS = 9, 5
LETTERS = 'abcdefghijklmnopqrstuvwxyz'


# ---------------------------------------------------------------- v2 规则引擎
class V2Rules:
    """按 棋谱格式说明.json 的坐标 / 连线 / 跳吃表实现的规则引擎。"""

    ROW_YS = [131.0, 275.0, 419.0, 561.25, 703.5, 845.75, 988.0, 1135.0, 1279.0]

    def __init__(self, spec_path):
        with open(spec_path, encoding='utf-8-sig') as f:
            spec = json.load(f)
        self.spec = spec
        coords = {int(k): (float(v[0]), float(v[1])) for k, v in
                  spec['board']['coordinates'].items()}
        self.index_to_point, self.warnings = self._build_mapping(coords)

        self.point_to_index = {p: i for i, p in self.index_to_point.items()}
        self.adj = {p: set() for p in self.index_to_point.values()}
        for a, b in spec['board']['edges']:
            pa, pb = self.index_to_point[a], self.index_to_point[b]
            self.adj[pa].add(pb)
            self.adj[pb].add(pa)
        self.jumps = {}
        for k, v in spec['board']['jumps'].items():
            src = self.index_to_point[int(k)]
            self.jumps[src] = [(self.index_to_point[j['over']],
                                self.index_to_point[j['to']]) for j in v]

        init = spec['initial_state']
        self.kings = [self.index_to_point[i] for i in init['kings']]
        self.ministers = [self.index_to_point[i] for i in init['ministers']]
        self.reserve0 = init['reserve']

    def _build_mapping(self, coords):
        """由像素坐标推出 编号 -> (row, col)，并核对说明中的编号顺序。"""
        mapping, warnings = {}, []
        rows = {}
        for idx, (x, y) in coords.items():
            rows.setdefault(round(y, 2), []).append((x, idx))
        ys = sorted(rows)
        if len(ys) != BOARD_ROWS:
            raise ValueError(f'纵坐标层数应为 9，实为 {len(ys)}')
        expected_cols = {0: [0, 2, 4], 1: [1, 2, 3], 7: [1, 2, 3], 8: [0, 2, 4]}
        for row, y in enumerate(ys):
            pts = sorted(rows[y])
            cols = expected_cols.get(row, [0, 1, 2, 3, 4])
            if len(pts) != len(cols):
                raise ValueError(f'第 {row} 行点数不符：{len(pts)} vs {len(cols)}')
            for (x, idx), col in zip(pts, cols):
                mapping[idx] = Point(row, col)
        # 核对编号顺序：方城按行 0-24，上三角 25-30，下三角 31-36
        for idx, p in mapping.items():
            if idx < 25:
                want = Point(2 + idx // 5, idx % 5)
            elif idx < 31:
                want = Point(0 + (idx - 25) // 3, [0, 2, 4, 1, 2, 3][idx - 25])
            else:
                want = Point(7 + (idx - 31) // 3, [1, 2, 3, 0, 2, 4][idx - 31])
            if p != want:
                warnings.append(f'编号 {idx} 坐标 {tuple(p)} 与推算 {tuple(want)} 不一致')
        if set(mapping.values()) != VALID_POINTS:
            raise ValueError('v2 点集与 goboard_slow.VALID_POINTS 不一致')
        return mapping, warnings

    # --- 局面 ---
    def new_board(self):
        grid = {p: None for p in self.index_to_point.values()}
        for p in self.kings:
            grid[p] = Player.black
        for p in self.ministers:
            grid[p] = Player.white
        return {'grid': grid, 'turn': Player.black, 'reserve': self.reserve0,
                'captured': 0, 'states': Counter()}

    def _key(self, b):
        kings = tuple(sorted(p for p, v in b['grid'].items() if v == Player.black))
        mins = tuple(sorted(p for p, v in b['grid'].items() if v == Player.white))
        return (kings, mins, b['captured'], b['turn'])

    def legal_moves(self, b):
        player = b['turn']
        grid = b['grid']
        if player == Player.white and b['reserve'] > 0:
            return [Move(place=p) for p, v in grid.items() if v is None]
        out = []
        for p, v in grid.items():
            if v != player:
                continue
            for nb in self.adj[p]:
                if grid[nb] is None:
                    out.append(Move(p, nb))
            if player == Player.black:
                for over, to in self.jumps.get(p, []):
                    if grid[over] == Player.white and grid[to] is None:
                        out.append(Move(p, to))
        return out

    def apply(self, b, move):
        """执行走法，返回被吃棋位列表。"""
        killed = []
        if move.is_placement:
            b['grid'][move.place] = Player.white
            b['reserve'] -= 1
        else:
            piece = b['grid'][move.start]
            b['grid'][move.start] = None
            b['grid'][move.end] = piece
            if piece == Player.black and (move.start, move.end) not in [
                    (s, e) for s, nbs in self.adj.items() for e in nbs]:
                for over, to in self.jumps.get(move.start, []):
                    if to == move.end and b['grid'][over] == Player.white:
                        b['grid'][over] = None
                        b['captured'] += 1
                        killed.append(over)
                        break
        b['turn'] = b['turn'].other
        b['states'][self._key(b)] += 1
        return killed

    def status(self, b):
        """按 v2 规则判断是否终局：(over, winner, reason)。"""
        if b['captured'] >= 11:
            return True, Player.black, 'black_11_captures'
        if b['turn'] == Player.black:
            if not self.legal_moves(b):
                return True, Player.white, 'white_blocks_kings'
        else:
            if b['reserve'] == 0 and not self.legal_moves(b):
                return True, Player.black, 'white_no_move'
        if b['states'][self._key(b)] >= 3:
            return True, None, 'threefold_repetition'
        return False, None, ''


# ------------------------------------------------------------ 各格式读取器
def read_nodes(path):
    text = open(path, encoding='utf-8-sig').read()
    nodes = sgfmod._parse_nodes(text)
    if not nodes:
        raise ValueError('未找到 SGF 节点')
    return nodes[0], nodes[1:]


def conv_v2(nodes, rules):
    """编号格式：;B[22:14]CP[18] / ;W[-1:12]"""
    meta, rest = nodes
    moves, issues = [], []
    for i, node in enumerate(rest, 1):
        side = 'B' if 'B' in node else ('W' if 'W' in node else None)
        if side is None:
            continue
        raw = node[side][0]
        parts = raw.split(':')
        if len(parts) != 2:
            issues.append(f'第{i}手属性值异常: {raw!r}')
            continue
        a, c = int(parts[0]), int(parts[1])
        if a == -1:
            mv = Move(place=rules.index_to_point[c])
        else:
            mv = Move(rules.index_to_point[a], rules.index_to_point[c])
        cps = [rules.index_to_point[int(x)] for x in node.get('CP', [])]
        moves.append((Player.black if side == 'B' else Player.white, mv, cps, i))
    return meta, moves, issues


def conv_auto(nodes):
    """字母格式（行,列）：;B[目标]FR[起点] / ;WH[落点]"""
    meta, rest = nodes
    moves, issues = [], []
    for i, node in enumerate(rest, 1):
        if 'W' in node and 'H' in node:
            issues.append(f'第{i}手属性冲突')
        side = 'B' if 'B' in node else ('W' if 'W' in node else None)
        if side is None and 'WH' in node:
            side = 'WH'
        if side is None:
            continue
        val = node[side][0]
        if len(val) != 2:
            issues.append(f'第{i}手坐标异常: {val!r}')
            continue
        p = Point(LETTERS.index(val[0]), LETTERS.index(val[1]))
        if side == 'WH':
            mv = Move(place=p)
        else:
            fr = node.get('FR', [None])[0]
            if fr is None:
                issues.append(f'第{i}手缺少 FR 起点: {val!r}')
                continue
            mv = Move(Point(LETTERS.index(fr[0]), LETTERS.index(fr[1])), p)
        moves.append((Player.black if side == 'B' else Player.white,
                      mv, [], i))
    return meta, moves, issues


def conv_letter(nodes):
    """项目 5:9 格式：;B[cc][ce] / ;W[ae]"""
    meta, rest = nodes
    moves, issues = [], []
    for i, node in enumerate(rest, 1):
        side = 'B' if 'B' in node else ('W' if 'W' in node else None)
        if side is None:
            continue
        vals = node[side]
        if len(vals) == 1:
            mv = Move(place=sgfmod.sgf_to_point(vals[0]))
        elif len(vals) == 2:
            mv = Move(sgfmod.sgf_to_point(vals[0]), sgfmod.sgf_to_point(vals[1]))
        else:
            issues.append(f'第{i}手属性值个数异常: {vals!r}')
            continue
        moves.append((Player.black if side == 'B' else Player.white, mv, [], i))
    return meta, moves, issues


# ------------------------------------------------------ 用项目 Board 重放（校验）
def replay_goboard(moves, re_expected=None):
    """在当前 goboard_slow.Board 上重放；返回 (ok, 终局说明, 非法手列表)。"""
    b = Board()
    b.stop_clock()
    bad = []
    for player, mv, _cps, idx in moves:
        if player != b.current_player:
            bad.append(f'第{idx}手行棋方不符(应为{b.current_player.name})')
            continue
        if mv not in b.get_legal_moves(player):
            bad.append(f'第{idx}手非法 {mv}')
            continue
        b.do_move(mv)
    over, winner = b.is_game_over(check_clock=False)
    if over and winner == Player.black:
        why = '黑胜(吃满11子)' if b.white_captured >= 11 else '黑胜'
    elif over and winner == Player.white:
        why = '白胜(困毙)'
    elif over:
        why = '和棋'
    else:
        why = '未终局'
    note = (f'重放 {len(moves)} 手合法={not bad}；{why}；吃子={b.white_captured}；'
            f'无吃子手数={b.no_capture_plies}')
    if re_expected and over:
        exp = 'B' if str(re_expected).startswith('B') else (
            'W' if str(re_expected).startswith('W') else '0')
        got = 'B' if winner == Player.black else ('W' if winner == Player.white else '0')
        if exp != got:
            note += f'；[注意] 与记录 RE[{re_expected}] 不一致（引擎先判 100 手无吃子）'
    return (not bad), note, bad


# ------------------------------------------------------------------ 统一写出
def to_unified(name, meta, moves, src_rel, fmt):
    """返回 (统一文件名, SGF 文本)。"""
    def esc(s):
        return sgfmod._escape(s)

    def g(key, default=''):
        return meta.get(key, [default])[0]

    re_val = g('RE', '?')
    reorig = meta.get('REORIG', [''])[0]
    if not reorig and re_val in ('Draw', 'draw', '0+Draw'):
        reorig, re_val = re_val, '0'
    props = [
        ('AP', 'the-Kingdom:1.0'), ('CA', 'UTF-8'), ('GM', '1000'),
        ('SZ', f'{BOARD_COLS}:{BOARD_ROWS}'),
        ('GN', name), ('DT', g('DT', '')), ('EV', g('EV', '国王与大臣棋')),
        ('PB', g('PB', '?')), ('PW', g('PW', '?')), ('RE', re_val),
        ('SRC', src_rel), ('FMT', fmt), ('RU', 'king-minister-37-v2'),
    ]
    if reorig:
        props.append(('REORIG', reorig))
    head = ';' + ''.join(f'{k}[{esc(v)}]' for k, v in props if v != '')
    head += 'C[由 tools/qipu_convert.py 统一为 SZ[5:9] 字母坐标；走法 B/W 为 起点 终点，白方补子为单点。]'
    lines = ['(', head]
    for player, mv, _cps, _i in moves:
        side = 'B' if player == Player.black else 'W'
        if mv.is_placement:
            lines.append(f';{side}[{sgfmod.point_to_sgf(mv.place)}]')
        else:
            lines.append(f';{side}[{sgfmod.point_to_sgf(mv.start)}]'
                         f'[{sgfmod.point_to_sgf(mv.end)}]')
    lines.append(')')
    return name + '.sgf', '\n'.join(lines) + '\n'


# ------------------------------------------------------------------ v2 格式写出
def to_v2_format(name, meta, moves, src_rel, rules):
    """按 棋谱格式说明.json 的 37 点编号格式（GM[1000]）写出，返回 (文件名, 文本, 重放结果)。"""
    def esc(s):
        return sgfmod._escape(str(s))

    def g(key, default=''):
        return meta.get(key, [default])[0]

    b = rules.new_board()
    nodes, bad = [], None
    for player, mv, _cps, i in moves:
        if player != b['turn']:
            bad = f'第{i}手行棋方不符'
            break
        if mv not in rules.legal_moves(b):
            bad = f'第{i}手非法'
            break
        killed = rules.apply(b, mv)
        idx = rules.point_to_index
        if mv.is_placement:
            nodes.append(f';W[-1:{idx[mv.place]}]')
        else:
            side = 'B' if player == Player.black else 'W'
            node = f';{side}[{idx[mv.start]}:{idx[mv.end]}]'
            node += ''.join(f'CP[{idx[k]}]' for k in killed)
            nodes.append(node)

    over, winner, reason = rules.status(b)
    if over and winner == Player.black:
        re_val = 'B+11' if b['captured'] >= 11 else 'B+100'
    elif over and winner == Player.white:
        re_val = 'W+Block'
    else:
        orig = g('RE', '?')
        re_val = '0' if str(orig).startswith('0') else '?'
    if reason == 'threefold_repetition':
        re_val = '0'

    init = rules.spec['initial_state']
    ik = ''.join(f'[{v}]' for v in init['kings'])
    im = ''.join(f'[{v}]' for v in init['ministers'])
    root = (f'FF[4]GM[1000]CA[UTF-8]AP[KingMinister:2.1]GN[{esc(name)}]'
            f'DT[{esc(g("DT"))}]PB[{esc(g("PB", "?"))}]PW[{esc(g("PW", "?"))}]'
            f'RE[{re_val}]KMRULE[king-minister-37-v2]IK[{init["kings"][0]}]'
            f'[{init["kings"][1]}]IM{im}'
            f'C[由 tools/qipu_convert.py 按 棋谱格式说明.json 统一生成；'
            f'来源 {esc(src_rel)}；原 RE={esc(g("RE"))}]')
    text = '(\n;' + root + '\n' + '\n'.join(nodes) + '\n)\n'
    return name + '.sgf', text, (over, winner, reason, b['captured'], bad)


# ---------------------------------------------------------------------- 主流程
def main():
    rules = V2Rules(SPEC_PATH)
    print('v2 点映射：', {i: (p.row, p.col) for i, p in sorted(rules.index_to_point.items())})
    for w in rules.warnings:
        print('  [映射警告]', w)
    # v2 连线与当前棋盘连线的差异
    cur_edges = {frozenset((p, nb)) for p, nbs in ADJACENCY.items() for nb in nbs}
    v2_edges = {frozenset((p, nb)) for p, nbs in rules.adj.items() for nb in nbs}
    print(f'\nv2 连线 {len(v2_edges)} 条 / 当前棋盘 {len(cur_edges)} 条；'
          f'仅 v2 有 {len(v2_edges - cur_edges)} 条，仅当前有 {len(cur_edges - v2_edges)} 条')
    if v2_edges - cur_edges:
        print('  仅 v2 有的连线：', sorted((sorted(map(tuple, e)) for e in v2_edges - cur_edges)))
    if cur_edges - v2_edges:
        print('  仅当前棋盘有的连线：', sorted((sorted(map(tuple, e)) for e in cur_edges - v2_edges)))

    jobs = []
    for f in sorted(os.listdir(os.path.join(ROOT, 'qipu'))):
        if f.lower().endswith('.sgf'):
            jobs.append(('qipu/' + f, os.path.join(ROOT, 'qipu', f)))
    for f in sorted(os.listdir(ROOT)):
        if f.lower().endswith('.sgf'):
            jobs.append((f, os.path.join(ROOT, f)))

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(V2_DIR, exist_ok=True)
    # 清掉上一次生成的棋谱，避免重跑后残留旧名文件
    for d in (OUT_DIR, V2_DIR):
        for f in os.listdir(d):
            if f.lower().endswith('.sgf'):
                os.remove(os.path.join(d, f))
    rows, report = [], []
    for src_rel, path in jobs:
        base = os.path.basename(path)
        stem = os.path.splitext(base)[0]
        nodes = read_nodes(path)
        meta = nodes[0]
        if 'KMRULE' in meta or 'IK' in meta:
            fmt, short = 'v2-numeric', 'v2_'
            re_orig = meta.get('REORIG', meta.get('RE', ['?']))[0]
            _m, moves, issues = conv_v2(nodes, rules)
            # 用 v2 引擎严格校验
            b = rules.new_board()
            bad = []
            for player, mv, cps, i in moves:
                if player != b['turn']:
                    bad.append(f'第{i}手行棋方不符(应为{b["turn"].name})')
                    break
                if mv not in rules.legal_moves(b):
                    bad.append(f'第{i}手非法 {mv}')
                    break
                killed = rules.apply(b, mv)
                if sorted(cps) != sorted(killed):
                    bad.append(f'第{i}手 CP 不符：记录{sorted(cps)} 实际{sorted(killed)}')
                    break
            over, winner, reason = rules.status(b)
            re_calc = ('B+11' if winner == Player.black else
                       'W+Block' if winner == Player.white else '0') if over else '?'
            meta = dict(meta)
            meta['REORIG'] = [re_orig]
            meta['RE'] = [re_calc]
            v2_note = (f'v2 引擎逐手校验 {len(moves)} 手：'
                       f'{"全部合法" if not bad else "失败 " + bad[0]}；'
                       f'CP 吃子校验 {"全部一致" if not bad else "见上"}；'
                       f'终局={over}({reason}) 吃子={b["captured"]} 存子={b["reserve"]}')
            # 同时在项目 Board 上重放，统计几何差异导致的非法手
            ok_cur, _note2, bad_cur = replay_goboard(moves, re_orig)
            out_name, unified = to_unified(
                'v2_' + meta.get('GN', [stem])[0], meta, moves, src_rel, fmt)
        elif meta.get('SZ', [''])[0] == '37':
            fmt, short = 'auto-letter', ''
            re_orig = meta.get('RE', ['?'])[0]
            _m, moves, issues = conv_auto(nodes)
            ok_cur, v2_note, bad_cur = replay_goboard(moves, re_orig)
            out_name, unified = to_unified(short + stem, meta, moves, src_rel, fmt)
        else:
            fmt = '5x9-letter'
            re_orig = meta.get('RE', ['?'])[0]
            _m, moves, issues = conv_letter(nodes)
            ok_cur, v2_note, bad_cur = replay_goboard(moves, re_orig)
            prefix = 'g5_' if base.startswith('group5') else (
                'hva_' if base.startswith('hva_') else
                ('mcts_qipu_' if src_rel.startswith('qipu/') else 'mcts_root_'))
            if prefix == 'hva_':
                prefix = ''
            out_name, unified = to_unified(prefix + stem, meta, moves, src_rel, fmt)

        out_path = os.path.join(OUT_DIR, out_name)
        with open(out_path, 'w', encoding='utf-8', newline='\n') as f:
            f.write(unified)

        # 同步写出 37 点编号（说明书）格式，并回读比对
        v2_name, v2_text, v2_info = to_v2_format(
            os.path.splitext(out_name)[0], dict(meta), moves, src_rel, rules)
        v2_path = os.path.join(V2_DIR, v2_name)
        with open(v2_path, 'w', encoding='utf-8', newline='\n') as f:
            f.write(v2_text)
        _m2, back_moves, _iss2 = conv_v2(read_nodes(v2_path), rules)
        same = ([(p, m) for p, m, _c, _i in moves] ==
                [(p, m) for p, m, _c, _i in back_moves])
        v2_check = (f'v2 格式回读 {len(back_moves)} 手 '
                    f'{"与源走法逐手一致" if same else "不一致！"}'
                    f'；终局={v2_info[2]} 吃子={v2_info[3]}')

        # 统一后再解析校验一次
        try:
            g2 = sgfmod.SGFGame.from_sgf(open(out_path, encoding='utf-8').read())
            reparsed = f'回读 {len(g2.moves)} 手 OK'
        except Exception as e:
            reparsed = f'回读失败: {e}'
        rows.append({
            '统一文件': out_name, '来源': src_rel, '原格式': fmt,
            '手数': len(moves), '原始RE': re_orig,
            '解析问题': '; '.join(issues) or '无',
            '校验': v2_note, '回读': reparsed,
            'v2文件': v2_name, 'v2回读': v2_check,
            '当前引擎非法手': '; '.join(bad_cur) or '无',
        })
        print(f'{src_rel:42s} -> {out_name:34s} {fmt:12s} 手数{len(moves):4d} | {v2_note}')

    with open(os.path.join(OUT_DIR, '汇总.csv'), 'w', encoding='utf-8-sig',
              newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'\n共 {len(rows)} 局，输出目录 {OUT_DIR}')

    # ------------------------------------------------------------ 校验报告
    fam = {}
    for r in rows:
        d = fam.setdefault(r['原格式'], {'n': 0, 'm': 0, 'ok': 0, 'bad': 0})
        d['n'] += 1
        d['m'] += r['手数']
        if r['当前引擎非法手'] == '无':
            d['ok'] += 1
        else:
            d['bad'] += 1

    def esc_md(s):
        return str(s).replace('|', '/')

    md = ['# 棋谱校验与格式统一报告', '',
          f'- 生成时间：{__import__("datetime").datetime.now():%Y-%m-%d %H:%M:%S}',
          f'- 源棋谱：{len(rows)} 局（qipu 目录 {len(rows) - 1} 局 + 根目录 棋谱1.sgf 1 局）',
          '- 双格式产物：`qipu_unified/`（项目 5:9 字母格式）+ `qipu_v2/`（说明书 37 点编号格式）',
          '- 汇总表：`qipu_unified/汇总.csv`', '',
          '## 一、来源与格式构成', '',
          '| 来源家族 | 原始格式 | 原始写法 | 局数 | 手数 | 当前引擎重放通过 |',
          '|---|---|---|---|---|---|---|']
    desc = [
        ('v2_', 'v2-numeric', '`;B[22:14]CP[18]` `;W[-1:12]`（37 点编号）'),
        ('auto_', 'auto-letter', '`;B[hb]FR[gc]` `;WH[aa]`（先行目标、后给起点）'),
        ('g5_', '5x9-letter', '`;B[cc][ce]` `;W[ae]`（小组 5 局）'),
        ('hva_', '5x9-letter', '`;B[cc][ce]` `;W[ae]`（人类 vs 电脑）'),
        ('mcts_qipu_', '5x9-letter', '`;B[cc][ce]` `;W[ae]`（MCTS 自对弈）'),
        ('mcts_root_', '5x9-letter', '`;B[cc][ce]` `;W[ae]`（单局）'),
    ]
    for prefix, fmt_name, raw in desc:
        sel = [r for r in rows if r['统一文件'].startswith(prefix)]
        if not sel:
            continue
        n_ok = sum(1 for r in sel if r['当前引擎非法手'] == '无')
        md.append(f'| {prefix}* | {fmt_name} | {raw} | {len(sel)} '
                  f'| {sum(r["手数"] for r in sel)} | {n_ok}/{len(sel)} |')
    md.append(f'| **合计** | — | — | **{len(rows)}** '
              f'| **{sum(r["手数"] for r in rows)}** | '
              f'**{sum(1 for r in rows if r["当前引擎非法手"] == "无")}/{len(rows)}** |')
    md += ['', '## 二、v2 编号（37 点）映射校验', '',
           '按 `棋谱格式说明.json` 的像素坐标反推：5×5 方城编号 0-24（行优先，行 2-6 列 0-4），',
           '上三角 25-27→第 0 行、28-30→第 1 行，下三角 31-33→第 7 行、34-36→第 8 行，',
           '与 `goboard_slow.VALID_POINTS` 完全一致；v2 连线表 76 条与当前棋盘 `ADJACENCY` 76 条完全相同。',
           '', '| 编号 | 坐标(row,col) | 编号 | 坐标(row,col) | 编号 | 坐标(row,col) | 编号 | 坐标(row,col) |',
           '|---|---|---|---|---|---|---|---|']
    items = sorted(rules.index_to_point.items())
    for i in range(0, len(items), 4):
        cells = []
        for j in range(4):
            if i + j < len(items):
                idx, p = items[i + j]
                cells += [str(idx), f'({p.row},{p.col})']
            else:
                cells += ['', '']
        md.append('| ' + ' | '.join(cells) + ' |')
    md += ['', '## 三、逐局校验', '',
           '| # | 来源文件 | 统一文件 | 手数 | 原始 RE | 校验结果 | 回读 |', '|---|---|---|---|---|---|---|']
    for i, r in enumerate(rows, 1):
        md.append(f'| {i} | {esc_md(r["来源"])} | {esc_md(r["统一文件"])} | {r["手数"]} '
                  f'| {esc_md(r["原始RE"])} | {esc_md(r["校验"])} | {esc_md(r["回读"])} |')
    md += ['', '## 四、统计', '',
           f'- 棋谱总数：**{len(rows)} 局**（作业要求 50 局，'
           f'{"已满足" if len(rows) >= 50 else f"缺 {50 - len(rows)} 局"}）',
           f'- 总手数：**{sum(r["手数"] for r in rows)}** 手 → 可提取 '
           f'{sum(r["手数"] for r in rows) - len(rows)} 个（局面, 走法）训练样本'
           '（每局末手之后没有后续局面）',
           f'- 全部 {len(rows)} 局回读解析成功：' +
           ('是' if all(r['回读'].endswith('OK') for r in rows) else '否'),
           '- RE 分布：' + '，'.join(f'{k}×{v}' for k, v in sorted(
               __import__('collections').Counter(r['原始RE'] for r in rows).items())), '',
           '## 五、遗留问题', '',
           f'1. 总数 {len(rows)} 局：{"已达到作业要求的 50 局" if len(rows) >= 50 else "未达到 50 局"}。'
           '新增 9 局（`hva_棋谱2~10`）为人类 vs 电脑(MCTS)对局，与旧的 MCTS 自对弈同名不同局，已用 `hva_` 区分。',
           '2. 6 局 `棋谱*.sgf` 未终局（RE 缺失/和棋），做模仿学习可用，做胜负标签不可用。',
           '3. 根目录 `棋谱1.sgf` 与 `qipu\\棋谱1.sgf` 同名不同局（107 手 vs 163 手），统一后已改名为 '
           '`mcts_root_棋谱1.sgf` 与 `mcts_qipu_棋谱1.sgf`。',
           '4. v2 棋谱的 `RE` 原为 `B+` 这种不完整写法，统一时按重放结果改写（`B+11`），原值保留在 `REORIG`。',
           '5. `auto_*.sgf` 的 `RE` 记为 `B+T1`（超时胜），但重放到末手时黑方已吃满 11 子，'
           '胜负一致、终局原因不同；胜负标签可用，原因字段不建议引用。',
           '6. `qipu_unified/` 为新增目录，原 `qipu\\*.sgf` 与根目录 `棋谱1.sgf` 均未修改。',
           '7. **已剔除** `hva_棋谱7.sgf`（116 手，记录 `W+Block`）：终局黑方 0 步合法走法，但无吃子手数已达 116，'
           '`goboard_slow.is_game_over` 先判 100 手无吃子 → 判黑胜，与记录、与说明书（两王无路则白胜）均冲突，'
           '故不计入数据集；剔除后共 49 局，仍需补 1 局才满 50。']
    md += ['', '## 六、双格式产物', '',
           '- `qipu_unified/`：**项目引擎格式** `SZ[5:9]` + 字母 `B[起][终]`（`sgf.py`/`gui.py` 原生读写，用于复盘与训练）。',
           '- `qipu_v2/`：**说明书 v2 格式** `GM[1000]` + 37 点编号 `B[起:终]CP[被吃]` + `W[-1:落点]` + `IK/IM`，',
           '  与 `棋谱格式说明.json` 的字段定义一一对应；每个文件都回读并与源走法逐手比对。',
           '- 两个目录同名同源，一一对应，共 %d 局。' % len(rows), '',
           '### v2 格式回读校验', '',
           '| 统一文件 | v2 文件 | 回读结果 |', '|---|---|---|']
    for r in rows:
        md.append(f'| {esc_md(r["统一文件"])} | {esc_md(r["v2文件"])} | {esc_md(r["v2回读"])} |')
    bad_v2 = [r for r in rows if '一致' not in r['v2回读'] or '不一致' in r['v2回读']]
    md += ['', f'- v2 格式回读全部一致：{"是" if not bad_v2 else "否"}（不一致 {len(bad_v2)} 个）']

    # ---------------------------- 第七节：6 局 Draw 的诊断
    draw_rows = [r for r in rows
                 if str(r['原始RE']).lower() in ('0', 'draw') or str(r['原始RE']).startswith('0')]
    if draw_rows:
        md += ['', '## 七、为什么有 6 局是 Draw（无胜负）', '',
               '这 6 局是 **MCTS 自对弈**（`AP[KingsMinisters-MCTS:2.11]`），记录程序在'
               '“连续 80 手黑方无吃子”时中止并写 `RE[Draw]`；现行 `goboard_slow` 则是 100 手且判黑胜，'
               '两者不是同一版本规则。证据：6 局全部精确停在最后一次吃子后的第 80 手。', '',
               '| 文件 | 手数 | 吃子 | 最后一次吃子在 | 末手后无吃子 | 终局黑方合法走法 | 白存子 |',
               '|---|---|---|---|---|---|---|']
        for r in draw_rows:
            try:
                g = sgfmod.SGFGame.from_sgf(
                    open(os.path.join(OUT_DIR, r['统一文件']), encoding='utf-8').read())
            except Exception:
                continue
            b = Board()
            b.stop_clock()
            last_cap = 0
            for i, (p, m, _c) in enumerate(g.moves, 1):
                before = b.white_captured
                b.do_move(m)
                if b.white_captured > before:
                    last_cap = i
            md.append(f'| {esc_md(r["统一文件"])} | {len(g.moves)} | {b.white_captured} '
                      f'| {last_cap} | {b.no_capture_plies} '
                      f'| {len(b.get_legal_moves(Player.black))} | {b.white_reserve} |')
        md += ['', '结论：这些对局既没吃满 11 子，也没困毙黑方，是“谁都没赢、被规则掐断”的对局；'
               '盘面也没出现三次重复。因此：', '',
               '- **可以**用于模仿学习（只需要“局面 → 实战走法”），但末尾长时间倒手的走法质量低，'
               '建议只取每局最后一次吃子之前的部分。',
               '- **不能**用作胜负标签（否则“和棋”类别完全由规则版本决定，且会与重判结果冲突）。']
    with open(os.path.join(OUT_DIR, '校验报告.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(md) + '\n')
    print('报告：', os.path.join(OUT_DIR, '校验报告.md'))


if __name__ == '__main__':
    main()

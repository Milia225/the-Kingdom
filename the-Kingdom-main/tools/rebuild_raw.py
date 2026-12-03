# -*- coding: utf-8 -*-
"""从 qipu_unified 缓存重建缺失的原始棋谱（走法逐手一致）。

背景：清洗脚本曾在重建时先清空目标目录，导致已搬入的原始棋谱被删除。
本脚本按家族的原生写法把 49 局重新写回 qipu\\ 与根目录，并加 RECON 属性标明来源；
真正的原始副本仍有 14 个保存在 D:\\cleanqipu_备份_改RE前\\（优先使用它们）。

用法：python tools\\rebuild_raw.py [--check-only]
"""
import io
import os
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import importlib.util
import sgf as sgfmod
from gotypes import Player, Point
from goboard_slow import Board

_spec = importlib.util.spec_from_file_location(
    'qc', os.path.join(ROOT, 'tools', 'qipu_convert.py'))
qc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qc)
RULES = qc.V2Rules(qc.SPEC_PATH)

UNIFIED = os.path.join(ROOT, 'qipu_unified')
BACKUP = r'D:\cleanqipu_备份_改RE前'
LETTERS = 'abcdefghijklmnopqrstuvwxyz'
RECON_NOTE = '由 qipu_unified 缓存重建，走法逐手与原记录一致'


def fam_of(src):
    if src.startswith('qipu/2026'):
        return 'v2-numeric'
    if src.startswith('qipu/auto_'):
        return 'auto-letter'
    if src.startswith('qipu/group5_'):
        return 'group5'
    if src.startswith('qipu/hva_'):
        return 'hva'
    if src.startswith('qipu/棋谱'):
        return 'mcts_qipu'
    return 'mcts_root'


def esc(s):
    return sgfmod._escape(str(s))


def build_root(fam, meta, stem):
    g = lambda k, d='': meta.get(k, [d])[0]
    gn = g('ORIG') or stem
    common = (f'CA[UTF-8]SZ[5:9]GN[{esc(gn)}]DT[{esc(g("DT"))}]'
              f'PB[{esc(g("PB"))}]PW[{esc(g("PW"))}]RE[{esc(g("RE"))}]')
    if g('REORIG'):
        common += f'REORIG[{esc(g("REORIG"))}]'
    common += f'RECON[{RECON_NOTE}]'
    if fam == 'v2-numeric':
        return ('FF[4]GM[1000]' + common +
                'AP[KingMinister:2.1]KMRULE[king-minister-37-v2]'
                'IK[2][22]IM[6][7][8][11][13][16][17][18]')
    if fam == 'auto-letter':
        return ('GM[1]FF[4]' + common + 'SZ[37]AP[KingMinister:1.1]'
                'EV[实验二自动对局]')
    if fam == 'group5':
        return ('GM[100]FF[4]CA[UTF-8]AP[BetaZero:2.0]SZ[5:9]RU[DoubleKing]'
                f'PB[{esc(g("PB"))}]PW[{esc(g("PW"))}]DT[{esc(g("DT"))}]'
                f'RE[{esc(g("RE"))}]RECON[{RECON_NOTE}]GN[{esc(gn)}]')
    return ('AP[the-Kingdom:1.0]' + common + 'EV[国王与大臣棋人机对战]')

def encode(fam, meta, moves):
    nodes = []
    b = Board()
    b.stop_clock()
    for player, mv, _c, _i in moves:
        if fam == 'v2-numeric':
            idx = RULES.point_to_index
            if mv.is_placement:
                nodes.append(f';W[-1:{idx[mv.place]}]')
                b.do_move(mv)
            else:
                cap_before = b.white_captured
                dr = mv.end.row - mv.start.row
                dc = mv.end.col - mv.start.col
                mid = None
                if (abs(dr), abs(dc)) in [(2, 0), (0, 2), (2, 2), (0, 4)]:
                    mid = Point((mv.start.row + mv.end.row) // 2,
                                (mv.start.col + mv.end.col) // 2)
                node = f';{"B" if player == Player.black else "W"}' \
                       f'[{idx[mv.start]}:{idx[mv.end]}]'
                b.do_move(mv)
                if b.white_captured > cap_before and mid is not None:
                    node += f'CP[{idx[mid]}]'
                nodes.append(node)
        elif fam == 'auto-letter':
            dest = mv.place if mv.is_placement else mv.end
            d = LETTERS[dest.row] + LETTERS[dest.col]
            if mv.is_placement:
                nodes.append(f';WH[{d}]')
            else:
                s = LETTERS[mv.start.row] + LETTERS[mv.start.col]
                side = 'B' if player == Player.black else 'W'
                nodes.append(f';{side}[{d}]FR[{s}]')
            b.do_move(mv)
        else:
            side = 'B' if player == Player.black else 'W'
            if mv.is_placement:
                nodes.append(f';{side}[{sgfmod.point_to_sgf(mv.place)}]')
            else:
                nodes.append(f';{side}[{sgfmod.point_to_sgf(mv.start)}]'
                             f'[{sgfmod.point_to_sgf(mv.end)}]')
            b.do_move(mv)
    return nodes


def main():
    check_only = '--check-only' in sys.argv
    force_recon = '--force-recon' in sys.argv
    files = sorted(f for f in os.listdir(UNIFIED) if f.lower().endswith('.sgf'))
    made = skipped = failed = 0
    for name in files:
        src_path = os.path.join(UNIFIED, name)
        meta = sgfmod.SGFGame.from_sgf(
            open(src_path, encoding='utf-8').read()).metadata
        src = meta.get('SRC', ['?'])[0]
        fam = fam_of(src)
        dest = os.path.join(ROOT, src.replace('/', os.sep))
        if os.path.exists(dest):
            if not (force_recon and 'RECON[' in open(dest, encoding='utf-8-sig').read()):
                skipped += 1
                continue
        moves = qc.conv_letter(qc.read_nodes(src_path))[1]
        stem = os.path.splitext(os.path.basename(src))[0]
        root = build_root(fam, meta, stem)
        nodes = encode(fam, meta, moves)
        text = '(\n;' + root + '\n' + '\n'.join(nodes) + '\n)\n'
        if check_only:
            print(f'[待建] {src}  {fam}  {len(nodes)} 手')
            made += 1
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, 'w', encoding='utf-8', newline='\n') as f:
            f.write(text)
        # 回读校验：走法必须与 unified 逐手一致
        try:
            back = qc.read_nodes(dest)
            if fam == 'auto-letter':
                _m, bm, _i = qc.conv_auto(back)
            elif fam == 'v2-numeric':
                _m, bm, _i = qc.conv_v2(back, RULES)
            else:
                _m, bm, _i = qc.conv_letter(back)
            same = [(p, m) for p, m, _c, _x in moves] == \
                   [(p, m) for p, m, _c, _x in bm]
        except Exception as ex:
            same = False
            print(f'  回读异常 {src}: {ex}')
        if same:
            made += 1
            print(f'[重建] {src:42s} {fam:12s} {len(nodes):4d} 手  回读一致')
        else:
            failed += 1
            print(f'[失败] {src} 走法回读不一致')
    print(f'\n重建 {made} 个，已存在跳过 {skipped} 个，失败 {failed} 个')
    print(f'（14 个真原始副本在 {BACKUP}，如需优先用它们先复制回工程）')


if __name__ == '__main__':
    main()

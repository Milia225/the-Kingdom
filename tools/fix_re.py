# -*- coding: utf-8 -*-
"""按重放实测结果修正棋谱根节点的 RE（仅改记录，不改走法）。

处理对象：qipu\\auto_*.sgf、qipu\\group5_*.sgf
改写内容：RE[旧值]  ->  RE[实测值]REORIG[旧值]FIX[说明]
备份目录：D:\\cleanqipu_备份_改RE前\\

用法：
  python tools\\fix_re.py            # 仅预览（dry-run）
  python tools\\fix_re.py --apply    # 实际写入
"""
import io
import os
import re
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
BACKUP = r'D:\cleanqipu_备份_改RE前'

import sgf as sgfmod
from gotypes import Player
from goboard_slow import Board

import importlib.util
_spec = importlib.util.spec_from_file_location(
    'qc', os.path.join(ROOT, 'tools', 'qipu_convert.py'))
qc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qc)

PATTERNS = ['qipu/auto_', 'qipu/group5_']


def load_moves(path):
    """按家族选择解析器，返回 (元数据, 走法列表, 总手数)。"""
    nodes = qc.read_nodes(path)
    meta, rest = nodes
    base = os.path.basename(path)
    if base.startswith('auto_'):
        _m, moves, _issues = qc.conv_auto(nodes)
    else:
        _m, moves, _issues = qc.conv_letter(nodes)
    return meta, moves, len(moves)


def replay_end(path):
    meta, moves, n = load_moves(path)
    b = Board()
    b.stop_clock()
    illegal = []
    for player, m, _c, i in moves:
        if player != b.current_player or m not in b.get_legal_moves(player):
            illegal.append(f'第{i}手')
            break
        b.do_move(m)
    if b.white_captured >= 11:
        end = 'B+11'
    elif not b.get_legal_moves(Player.black):
        end = 'W+Block'
    elif b.no_capture_plies >= 100:
        end = 'B+100'
    else:
        end = None
    return meta.get('RE', ['?'])[0], end, n, illegal, b


def main():
    apply = '--apply' in sys.argv
    files = []
    for d in ('qipu',):
        for f in sorted(os.listdir(os.path.join(ROOT, d))):
            rel = f'{d}/{f}'
            if f.lower().endswith('.sgf') and any(rel.startswith(p) for p in PATTERNS):
                files.append((rel, os.path.join(ROOT, d, f)))

    print(f'{len(files)} 个文件待检查；模式：{"写入" if apply else "预览（不写）"}')
    print(f'{"文件":34s} {"旧RE":9s} {"实测":9s} {"手数":>4s} 动作')
    changed = skipped = 0
    for rel, path in files:
        old, new, n, illegal, b = replay_end(path)
        if illegal:
            print(f'{rel:34s} {old:9s} {"-":9s} {n:4d} 跳过（有非法走法 {illegal[0]}）')
            continue
        if new is None:
            print(f'{rel:34s} {old:9s} {"无终局":9s} {n:4d} 跳过（局面未终局，不能改）')
            continue
        if old == new:
            skipped += 1
            print(f'{rel:34s} {old:9s} {new:9s} {n:4d} 无需修改')
            continue
        changed += 1
        note = f'RE 已按重放实测修正：原 {old} -> {new}；走法未改动'
        print(f'{rel:34s} {old:9s} {new:9s} {n:4d} 改写 + 备份')
        if not apply:
            continue
        raw = open(path, 'rb').read()
        bom = raw.startswith(b'\xef\xbb\xbf')
        text = raw.decode('utf-8-sig')
        new_text, cnt = re.subn(r'RE\[([^\]]*)\]',
                                lambda m: f'RE[{new}]REORIG[{m.group(1)}]FIX[{note}]',
                                text, count=1)
        if cnt != 1:
            print('    !! 未找到 RE 属性，跳过')
            continue
        os.makedirs(BACKUP, exist_ok=True)
        bpath = os.path.join(BACKUP, os.path.basename(path))
        if not os.path.exists(bpath):
            open(bpath, 'wb').write(raw)
        data = new_text.encode('utf-8')
        if bom:
            data = b'\xef\xbb\xbf' + data
        open(path, 'wb').write(data)
        # 写后回读校验
        meta2, moves2, n2 = load_moves(path)
        ok = (meta2.get('RE', ['?'])[0] == new and n2 == n)
        print(f'    回读: RE={meta2.get("RE", ["?"])[0]} 手数={n2} -> {"OK" if ok else "失败"}')

    print(f'\n需修改 {changed} 个，无需修改 {skipped} 个'
          f'{"；备份在 " + BACKUP if apply and changed else ""}')


if __name__ == '__main__':
    main()

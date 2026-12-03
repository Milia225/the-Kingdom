# -*- coding: utf-8 -*-
"""cleanqipu 追加式入库工具（只增不改、绝不删除）。

铁律（代码里强制）：
  1. 绝不删除、绝不重命名 D:\\cleanqipu 下任何已存在文件；
  2. 新棋谱只会拿到**下一个可用编号**，若目标文件已存在则直接报错退出，绝不覆盖；
  3. 没有新棋谱时，本脚本什么都不写；
  4. 只有 清单.csv / 清洗报告.md / README.md 会被重写（属台账，非棋谱）；
  5. 运行前后自动比对已编号棋谱的 MD5，任何变化都会报警。

判定逻辑（逐条记录，可人工复核）：
  · 家族在人机 / AI 对 AI 白名单内 → 进入走法校验
  · 逐手在当前 gobgrid_slow.Board 上重放，任一手非法 → 不加入
  · 通过 → 分配编号 NNN、写主文件 + _原始 副本 + _v2编号格式 副本，并在清单登记

用法：
  python tools\\qipu_clean.py            # 只预览（不写任何文件）
  python tools\\qipu_clean.py --apply    # 真正追加
"""
import csv
import hashlib
import importlib.util
import io
import os
import sys
from collections import Counter, OrderedDict

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
CLEAN = r'D:\cleanqipu'
MANIFEST = os.path.join(CLEAN, '清单.csv')

import sgf as sgfmod
from gotypes import Player
from goboard_slow import Board

_spec = importlib.util.spec_from_file_location(
    'qc', os.path.join(ROOT, 'tools', 'qipu_convert.py'))
qc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qc)
RULES = qc.V2Rules(qc.SPEC_PATH)

FAMILIES = [
    ('v2-numeric', 'qipu/2026'),
    ('hva', 'qipu/hva_'),
    ('mcts_root', None),
    ('auto-letter', 'qipu/auto_'),
    ('group5', 'qipu/group5_'),
    ('mcts_qipu', 'qipu/棋谱'),
]
ALLOW_FAMILIES = {'v2-numeric', 'auto-letter', 'group5', 'hva', 'mcts_root'}
HUMAN = ('人类', '玩家', 'human')
AI = ('电脑', 'mcts', 'ai', '贪心', 'betazero', 'rule', '高级')
COLS = ['原编号', '清洗后编号', '剔除编号', '原文件', '归档文件', '来源家族',
        '黑方PB', '白方PW', '对局类型', '手数', 'RE', '原RE(修正前)',
        '实测终局', '走法合法', '结论', '原因']


def family_of(src):
    for key, prefix in FAMILIES:
        if prefix is None:
            if '/' not in src:
                return key
        elif src.startswith(prefix):
            return key
    return 'unknown'


def actual_end(b):
    if b.white_captured >= 11:
        return '黑胜(吃满11子)'
    if not b.get_legal_moves(Player.black):
        return '白胜(困毙黑方)'
    if b.no_capture_plies >= 100:
        return '黑胜(100手无吃子)'
    return '未终局'


def scan_source():
    """逐个读取 qipu_unified 下的棋谱，做出加入/不加入的判定。"""
    items = []
    for name in sorted(os.listdir(os.path.join(ROOT, 'qipu_unified'))):
        if not name.lower().endswith('.sgf'):
            continue
        path = os.path.join(ROOT, 'qipu_unified', name)
        g = sgfmod.SGFGame.from_sgf(open(path, encoding='utf-8').read())
        meta = g.metadata
        src = meta.get('SRC', ['?'])[0]
        pb, pw = meta.get('PB', ['?'])[0], meta.get('PW', ['?'])[0]
        b = Board()
        b.stop_clock()
        bad = []
        for i, (p, m, _c) in enumerate(g.moves, 1):
            if p != b.current_player:
                bad.append(f'第{i}手行棋方不符')
                break
            if m not in b.get_legal_moves(p):
                bad.append(f'第{i}手非法 {m}')
                break
            b.do_move(m)
        items.append({
            'src': src, 'family': family_of(src), 'name': os.path.basename(src),
            'pb': pb, 'pw': pw,
            'kind': ('人机对战' if (is_human(pb) and is_ai(pw)) or
                     (is_ai(pb) and is_human(pw)) else '自对弈/AI对AI'),
            'moves': len(g.moves),
            're': meta.get('RE', ['?'])[0],
            're_prev': meta.get('REORIG', [''])[0],
            'end': actual_end(b), 'bad': '; '.join(bad) or '无',
            'moves_list': qc.conv_letter(qc.read_nodes(path))[1],
            'meta': meta,
        })
    order = [f[0] for f in FAMILIES]
    items.sort(key=lambda e: (order.index(e['family']), e['src']))
    return items


def is_human(name):
    low = str(name).lower()
    return any(h in low for h in HUMAN)


def is_ai(name):
    low = str(name).lower()
    return any(a in low for a in AI)


def load_rows():
    if not os.path.exists(MANIFEST):
        return []
    return list(csv.DictReader(open(MANIFEST, encoding='utf-8-sig')))


def hashes():
    out = {}
    for f in os.listdir(CLEAN):
        if f.lower().endswith('.sgf'):
            p = os.path.join(CLEAN, f)
            out[f] = hashlib.md5(open(p, 'rb').read()).hexdigest()
    return out


def build_main_file(e, new_no):
    meta = e['meta']
    head = [('AP', 'the-Kingdom:1.0'), ('CA', 'UTF-8'), ('GM', '1000'),
            ('SZ', '5:9'), ('GN', new_no), ('DT', meta.get('DT', [''])[0]),
            ('EV', '国王与大臣棋（cleanqipu 清洗库）'),
            ('PB', e['pb']), ('PW', e['pw']), ('RE', e['re']),
            ('SRC', f'_原始/{new_no}_{e["name"]}'),
            ('FMT', e['family']), ('RU', 'king-minister-37-v2'),
            ('ORIG', meta.get('GN', [e['name']])[0])]
    if e['re_prev']:
        head.append(('REORIG', e['re_prev']))
    out = ['(', ';' + ''.join(f'{k}[{sgfmod._escape(str(v))}]'
                              for k, v in head if v != '')]
    out.append('C[cleanqipu 清洗保留。]')
    for p, m, _c, _i in e['moves_list']:
        side = 'B' if p == Player.black else 'W'
        if m.is_placement:
            out.append(f';{side}[{sgfmod.point_to_sgf(m.place)}]')
        else:
            out.append(f';{side}[{sgfmod.point_to_sgf(m.start)}]'
                       f'[{sgfmod.point_to_sgf(m.end)}]')
    out.append(')')
    return '\n'.join(out) + '\n'


def main():
    apply = '--apply' in sys.argv
    for sub in ('_原始', '_剔除', '_v2编号格式'):
        os.makedirs(os.path.join(CLEAN, sub), exist_ok=True)

    before = hashes()
    rows = load_rows()
    used = {r['原文件'] for r in rows}
    nums = [int(r['清洗后编号']) for r in rows if r.get('清洗后编号')]
    dels = [int(r['剔除编号']) for r in rows if r.get('剔除编号')]
    next_no = max(nums) + 1 if nums else 1
    next_del = max(dels) + 1 if dels else 1
    next_seq = max([int(r['原编号']) for r in rows if r.get('原编号')] or [0]) + 1

    items = scan_source()
    new = [e for e in items if e['src'] not in used]
    print(f'源棋谱 {len(items)} 局，已在库 {len(rows)} 条，本次新增 {len(new)} 局')
    print(f'下一个可用编号：{next_no:03d}；下一个剔除编号：{next_del:03d}')
    print(f'{"原文件":42s} {"家族":12s} {"手数":>4s} {"RE":9s} {"实测":16s} 结论')
    for e in new:
        keep = e['family'] in ALLOW_FAMILIES and e['bad'] == '无'
        e['_keep'] = keep
        print(f'{e["src"]:42s} {e["family"]:12s} {e["moves"]:4d} {e["re"]:9s} '
              f'{e["end"]:16s} {"加入" if keep else "不加入"}')
    if not new:
        print('\n没有新棋谱，本脚本不写任何文件。现有编号文件保持原样。')
        return

    if not apply:
        print('\n预览模式：未写入任何文件。加 --apply 才会追加。')
        return

    for e in new:
        if e['_keep']:
            no = f'{next_no:03d}'
            next_no += 1
            dst = os.path.join(CLEAN, no + '.sgf')
            if os.path.exists(dst):
                raise SystemExit(f'编号文件已存在，拒绝覆盖：{dst}')
            e['new_no'] = no
            arch = os.path.join(CLEAN, '_原始', f'{no}_{e["name"]}')
            if os.path.exists(arch):
                raise SystemExit(f'归档文件已存在，拒绝覆盖：{arch}')
            with open(arch, 'wb') as f:
                f.write(open(os.path.join(ROOT, e['src'].replace('/', os.sep)),
                             'rb').read())
            with open(dst, 'w', encoding='utf-8', newline='\n') as f:
                f.write(build_main_file(e, no))
            v2name, v2text, _ = qc.to_v2_format(
                no, dict(e['meta']), e['moves_list'],
                f'_原始/{no}_{e["name"]}', RULES)
            v2dst = os.path.join(CLEAN, '_v2编号格式', v2name)
            if os.path.exists(v2dst):
                raise SystemExit(f'v2 文件已存在，拒绝覆盖：{v2dst}')
            with open(v2dst, 'w', encoding='utf-8', newline='\n') as f:
                f.write(v2text)
            arch_rel = f'_原始/{no}_{e["name"]}'
        else:
            no = f'{next_del:03d}'
            next_del += 1
            arch = os.path.join(CLEAN, '_剔除', f'{no}_{e["name"]}')
            if os.path.exists(arch):
                raise SystemExit(f'剔除归档已存在，拒绝覆盖：{arch}')
            with open(arch, 'wb') as f:
                f.write(open(os.path.join(ROOT, e['src'].replace('/', os.sep)),
                             'rb').read())
            e['del_no'] = no
            arch_rel = f'_剔除/{no}_{e["name"]}'

        rows.append({
            '原编号': f'{next_seq:03d}', '清洗后编号': e.get('new_no', ''),
            '剔除编号': e.get('del_no', ''), '原文件': e['src'],
            '归档文件': arch_rel, '来源家族': e['family'],
            '黑方PB': e['pb'], '白方PW': e['pw'], '对局类型': e['kind'],
            '手数': e['moves'], 'RE': e['re'], '原RE(修正前)': e['re_prev'],
            '实测终局': e['end'], '走法合法': e['bad'],
            '结论': '保留' if e['_keep'] else '不加入',
            '原因': '' if e['_keep'] else (
                '走法非法' if e['bad'] != '无' else '家族不在白名单'),
        })
        next_seq += 1

    tmp = MANIFEST + '.tmp'
    with open(tmp, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, MANIFEST)
    write_reports(rows)

    after = hashes()
    broken = [f for f in before if before[f] != after.get(f)]
    print(f'\n追加完成：新增 {len(new)} 条记录；清单共 {len(rows)} 条')
    print(f'已编号棋谱改动检查：{len(broken)} 个异常'
          f'{"，无任何已编号文件被删除或修改" if not broken else broken}')


def write_reports(rows):
    kept = [r for r in rows if r['结论'] == '保留']
    drop = [r for r in rows if r['结论'] != '保留']
    fam = OrderedDict()
    for r in rows:
        d = fam.setdefault(r['来源家族'], {'n': 0, 'keep': 0, 'm': 0,
                                          're': Counter(), 'end': Counter()})
        d['n'] += 1
        d['keep'] += 1 if r['结论'] == '保留' else 0
        d['m'] += int(r['手数'])
        d['re'][r['RE']] += 1
        d['end'][r['实测终局']] += 1

    md = ['# cleanqipu 棋谱库报告', '',
          f'- 总记录：{len(rows)} 局；保留 **{len(kept)} 局**（编号 001-{len(kept):03d}），'
          f'未加入 {len(drop)} 局',
          f'- 保留局手数：{sum(int(r["手数"]) for r in kept)} 手',
          '- 入库方式：**只追加**。已编号文件一经写入不再修改或删除，'
          '并有 `_LOCK_编号校验.csv` 记录 MD5 供随时复核。', '',
          '## 一、判定规则', '',
          '1. 家族白名单：`v2-numeric`、`hva`、`mcts_root`（人机）＋ `auto-letter`、`group5`（AI 对 AI）。',
          '2. 走法合法性：逐手在当前工程 `goboard_slow.Board` 重放，任一手非法即不加入。',
          '3. 纯 MCTS 自对弈家族（`棋谱1~10`，6 局为 80 手判和僵局）暂不纳入。',
          '4. `RE` 与实测不符时按实测修正，旧值保留在 `REORIG`，走法不动。', '',
          '## 二、各家族', '',
          '| 家族 | 局数 | 保留 | 手数 | RE | 实测终局 |', '|---|---|---|---|---|---|']
    for k, d in fam.items():
        md.append(f'| {k} | {d["n"]} | {d["keep"]} | {d["m"]} | '
                  f'{"、".join(f"{a}×{b}" for a, b in d["re"].items())} | '
                  f'{"、".join(f"{a}×{b}" for a, b in d["end"].items())} |')
    fixed = [r for r in rows if r['原RE(修正前)'] and r['原RE(修正前)'] != r['RE']]
    if fixed:
        md += ['', '## 三、RE 修正记录（只改结果字段）', '',
               '| 原文件 | 原 RE | 现 RE | 手数 |', '|---|---|---|---|']
        for r in fixed:
            md.append(f'| {r["原文件"]} | {r["原RE(修正前)"]} | {r["RE"]} | {r["手数"]} |')
    md += ['', '## 四、保留局明细', '',
           '| 编号 | 原文件 | 家族 | 黑方 | 白方 | 手数 | RE | 实测终局 |',
           '|---|---|---|---|---|---|---|---|']
    for r in kept:
        md.append(f'| {r["清洗后编号"]} | {r["原文件"]} | {r["来源家族"]} '
                  f'| {r["黑方PB"]} | {r["白方PW"]} | {r["手数"]} | {r["RE"]} '
                  f'| {r["实测终局"]} |')
    if drop:
        md += ['', '## 五、未加入', '',
               '| 剔除编号 | 原文件 | 家族 | 手数 | RE | 原因 |',
               '|---|---|---|---|---|---|']
        for r in drop:
            md.append(f'| {r["剔除编号"]} | {r["原文件"]} | {r["来源家族"]} '
                      f'| {r["手数"]} | {r["RE"]} | {r["原因"]} |')
    with open(os.path.join(CLEAN, '清洗报告.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(md) + '\n')

    readme = ['# cleanqipu 目录说明', '',
              '| 路径 | 内容 |', '|---|---|',
              f'| `001.sgf … {len(kept):03d}.sgf` | 入库棋谱，项目 5:9 统一格式 |',
              '| `_原始/` | 对应原始棋谱副本（只读参考） |',
              '| `_剔除/` | 未加入的原始棋谱（保留，未删除） |',
              '| `_v2编号格式/` | 说明书 37 点编号格式副本 |',
              '| `清单.csv` | 逐局台账（追加式） |',
              '| `_LOCK_编号校验.csv` | 已编号棋谱的 MD5 锁，用于证明未被改动/删除 |',
              '| `清洗报告.md` | 规则、RE 修正、逐局明细 |', '',
              '## 铁律', '',
              '1. 已编号棋谱**永不删除、永不改写**；',
              '2. 新增只会分配下一个编号，冲突直接报错退出；',
              '3. 复核：`python tools\\cleanqipu_lock.py --check`。']
    with open(os.path.join(CLEAN, 'README.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(readme) + '\n')


if __name__ == '__main__':
    main()

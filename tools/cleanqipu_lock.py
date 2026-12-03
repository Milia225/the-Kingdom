# -*- coding: utf-8 -*-
"""cleanqipu 编号文件哈希锁：只读校验，绝不修改/删除任何棋谱。

用途：证明 D:\\cleanqipu 下已编号的 *.sgf 从未被删除或改动。

用法：
  python tools\\cleanqipu_lock.py --init    # 首次登记哈希（只新增锁文件）
  python tools\\cleanqipu_lock.py --check   # 对比当前与锁文件
"""
import csv
import hashlib
import io
import os
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
CLEAN = r'D:\cleanqipu'
LOCK = os.path.join(CLEAN, '_LOCK_编号校验.csv')


def files():
    out = []
    for f in sorted(os.listdir(CLEAN)):
        if f.lower().endswith('.sgf') and os.path.isfile(os.path.join(CLEAN, f)):
            out.append(f)
    return out


def sig(path):
    raw = open(path, 'rb').read()
    return hashlib.md5(raw).hexdigest().upper(), len(raw)


def main():
    mode = '--check' if '--check' in sys.argv else ('--init' if '--init' in sys.argv else '')
    if mode == '--init':
        rows = []
        for f in files():
            h, n = sig(os.path.join(CLEAN, f))
            rows.append({'编号': os.path.splitext(f)[0], '文件': f, '字节': n, 'MD5': h})
        tmp = LOCK + '.tmp'
        with open(tmp, 'w', encoding='utf-8-sig', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=['编号', '文件', '字节', 'MD5'])
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, LOCK)
        print(f'已登记 {len(rows)} 个编号棋谱的哈希 -> {LOCK}')
        return

    if not os.path.exists(LOCK):
        print('锁文件不存在，请先 --init')
        return
    lock = list(csv.DictReader(open(LOCK, encoding='utf-8-sig')))
    cur = {f: sig(os.path.join(CLEAN, f)) for f in files()}
    missing, changed = [], []
    for r in lock:
        f = r['文件']
        if f not in cur:
            missing.append(f)
        elif cur[f][0] != r['MD5'] or str(cur[f][1]) != r['字节']:
            changed.append(f)
    extra = sorted(set(cur) - {r['文件'] for r in lock})
    print(f'锁内 {len(lock)} 个；当前目录 {len(cur)} 个')
    print(f'缺失：{len(missing)}  {missing if missing else "无"}')
    print(f'被改动：{len(changed)}  {changed if changed else "无"}')
    print(f'新增（未登记）：{len(extra)}  {extra if extra else "无"}')
    print('结论：', '全部完好，未被删除或修改' if not missing and not changed
          else '存在异常，请立即排查')


if __name__ == '__main__':
    main()

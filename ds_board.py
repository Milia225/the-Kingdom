# ds_board.py
# 深度搜索**专用**快速棋盘：扁平 45 格 + make/unmake 栈 + Zobrist 增量哈希。
#
# 为什么另起一份而不复用 goboard_slow.Board：
#   1. Board 每次搜索节点都要 _fast_clone（复制 grid + state_counts 字典 + 时钟字典），
#      单个节点要 2~20 μs，深度搜索 90% 的时间都花在这上面；
#   2. Board.do_move 里 _settle_clock() 会调 time.time()，搜索树里毫无意义；
#   3. Board 的走法是 Move/Point 对象，枚举哈希在 profile 里占到 11%。
#   本文件的 make/unmake 是原地修改 + 撤销记录，走法用 int 编码，约快一个数量级。
#
# 与 goboard_slow.Board 的**语义等价性**必须逐条守住（改动规则时两边一起改）：
#   - 白方有预备子时只能落子；预备子用完后白方只能沿线走一格（不能吃子）；
#   - 黑方可以沿线走一格，也可以沿直线跳过一颗白子落到其后的空点（横/竖/斜/长横）；
#   - 黑方吃子会 white_captured += 1 且 no_capture_plies 清零，否则 +1；
#   - 换手后若白方预备子为 0 且无任何走法，白方被跳过（黑方连走）；
#   - 终局顺序：黑吃满 11 子 → 黑胜；（仅 NO_CAPTURE_IS_WIN=True 的旧规则）100 手无吃子 → 黑胜；
#     黑方无路可走 → 白胜；
#     同一局面达到 repeat_limit 次 → 和棋。
#
# 依赖边界：只 import gotypes / goboard_slow（取常量与邻接表）。只有 ai_advanced 使用本文件。

from gotypes import Player, Point, Move
from goboard_slow import (VALID_POINTS, ADJACENCY, WHITE_CAPTURES_TO_WIN,
                          NO_CAPTURE_PLY_LIMIT, NO_CAPTURE_IS_WIN)

EMPTY = 0
BLACK = 1
WHITE = 2

_PLAYER_OF = (None, Player.black, Player.white)
_MASK64 = (1 << 64) - 1

# ================= 预计算表 =================

_INDEX_OF = {p: p.row * 5 + p.col for p in VALID_POINTS}
VALID_IDX = tuple(sorted(_INDEX_OF.values()))

NEIGH = [()] * 45        # 沿线相邻点（一步可走）
JUMP = [()] * 45         # ((被跳过的点, 落点), ...) 黑方跳吃几何
CAP_MID = [[-1] * 45 for _ in range(45)]   # CAP_MID[起点][落点] = 被吃子位置

for _p in VALID_POINTS:
    _i = _INDEX_OF[_p]
    _nb = [_INDEX_OF[q] for q in ADJACENCY[_p]]
    NEIGH[_i] = tuple(_nb)
    _jumps = []
    for _q in ADJACENCY[_p]:
        _dr = _q.row - _p.row
        _dc = _q.col - _p.col
        _t = Point(_q.row + _dr, _q.col + _dc)
        if _t in VALID_POINTS and _t in ADJACENCY[_q]:
            _jumps.append((_INDEX_OF[_q], _INDEX_OF[_t]))
    JUMP[_i] = tuple(_jumps)

for _a in VALID_IDX:
    for _mid, _dest in JUMP[_a]:
        if _dest not in NEIGH[_a]:          # 走路与跳吃落点不可能重合；防御性检查
            CAP_MID[_a][_dest] = _mid
del _p, _i, _nb, _jumps, _q, _dr, _dc, _t, _a, _mid, _dest

# ================= Zobrist =================

import random as _random

_rng = _random.Random(0x4B1D0F5EED)
ZOB = [[_rng.getrandbits(64) for _ in range(3)] for _ in range(45)]
SIDE_ZOB = (0, _rng.getrandbits(64), _rng.getrandbits(64))
_M1 = 0x9E3779B97F4A7C15
_M2 = 0xC2B2AE3D27D4EB4F


def _fingerprint(h, reserve, captured):
    """把「含行棋方的盘面哈希 + 预备子 + 吃子数」合成局面指纹。

    与 Board.position_key() 的信息一致（**不含 no_capture_plies**，否则重复判定失效）。
    h 必须已经包含 SIDE_ZOB[current]。
    """
    return (h ^ ((reserve * _M1) & _MASK64) ^ ((captured * _M2) & _MASK64))


def hash_position_key(key):
    """把 Board.position_key() 的元组键换算成同一套 Zobrist 指纹（供导入历史局面计数）。"""
    grid, player, reserve, captured = key
    h = 0
    for r in range(9):
        row = grid[r]
        base = r * 5
        for c in range(5):
            piece = row[c]
            if piece is not None:
                h ^= ZOB[base + c][BLACK if piece is Player.black else WHITE]
    current = BLACK if player is Player.black else WHITE
    return _fingerprint(h ^ SIDE_ZOB[current], reserve, captured)


# ================= 棋盘 =================

class DSBoard:
    """搜索用棋盘。对外（给 ds_eval）仍保留 get() / white_captured / no_capture_plies 接口。"""

    __slots__ = ('grid', 'current', 'white_reserve', 'white_captured',
                 'no_capture_plies', 'repeat_limit', 'h', 'rep', 'counts', 'stack', 'emask')

    def __init__(self):
        self.grid = [EMPTY] * 45
        self.current = BLACK
        self.white_reserve = 15
        self.white_captured = 0
        self.no_capture_plies = 0
        self.repeat_limit = 0
        self.h = 0
        self.rep = 0
        self.counts = {}
        self.stack = []
        self.emask = 0      # 空格位图（45 位，1 = 空），make/unmake 增量维护

    # ---------- 构造 ----------
    @classmethod
    def from_board(cls, board):
        """从 goboard_slow.Board 复制出一块搜索棋盘（每步棋只做一次）。"""
        self = cls.__new__(cls)
        grid = [EMPTY] * 45
        h = 0
        emask = 0
        for p in VALID_POINTS:
            piece = board.grid[p.row][p.col]
            if piece is not None:
                code = BLACK if piece is Player.black else WHITE
                i = p.row * 5 + p.col
                grid[i] = code
                h ^= ZOB[i][code]
            else:
                emask |= 1 << (p.row * 5 + p.col)
        self.grid = grid
        self.emask = emask
        self.current = BLACK if board.current_player is Player.black else WHITE
        self.white_reserve = board.white_reserve
        self.white_captured = board.white_captured
        self.no_capture_plies = board.no_capture_plies
        self.repeat_limit = getattr(board, 'repeat_limit', 0)
        h ^= SIDE_ZOB[self.current]
        self.h = h
        self.rep = _fingerprint(h, board.white_reserve, board.white_captured)
        # 导入真实对局里每个局面的出现次数（重复判和要用）
        counts = {}
        for key, n in getattr(board, 'state_counts', {}).items():
            counts[hash_position_key(key)] = n
        counts[self.rep] = counts.get(self.rep, 1)
        self.counts = counts
        self.stack = []
        return self

    # ---------- 给 ds_eval 用的最小接口 ----------
    def get(self, point):
        """同 Board.get()：返回 Player / None（供评估函数原样调用）。"""
        return _PLAYER_OF[self.grid[point[0] * 5 + point[1]]]

    def get_legal_moves(self, player):
        """与 Board.get_legal_moves 同名的兼容入口；返回的是 int 走法编码。

        评估函数只用 len() / 真值判断，所以不会去解析 Move 对象。
        """
        return self.legal(BLACK if player is Player.black else WHITE)

    # ---------- 走法编码 ----------
    # 落子：-(i+1)；走子/跳吃：start*45+end
    @staticmethod
    def to_move(code):
        if code < 0:
            i = -code - 1
            return Move(place=Point(i // 5, i % 5))
        a, b = divmod(code, 45)
        return Move(Point(a // 5, a % 5), Point(b // 5, b % 5))

    @staticmethod
    def from_move(move):
        if move.is_placement:
            return -(move.place.row * 5 + move.place.col + 1)
        return (move.start.row * 5 + move.start.col) * 45 + (move.end.row * 5 + move.end.col)

    @staticmethod
    def is_capture_code(grid, code):
        if code < 0:
            return False
        a, b = divmod(code, 45)
        mid = CAP_MID[a][b]
        return mid >= 0 and grid[mid] == WHITE

    # ---------- 走法生成 ----------
    def legal(self, current=None):
        if current is None:
            current = self.current
        g = self.grid
        out = []
        if current == WHITE:
            if self.white_reserve > 0:
                for i in VALID_IDX:
                    if g[i] == EMPTY:
                        out.append(-i - 1)
                return out
            for i in VALID_IDX:
                if g[i] == WHITE:
                    base = i * 45
                    for j in NEIGH[i]:
                        if g[j] == EMPTY:
                            out.append(base + j)
            return out
        for i in VALID_IDX:
            if g[i] == BLACK:
                base = i * 45
                for j in NEIGH[i]:
                    if g[j] == EMPTY:
                        out.append(base + j)
                for mid, dest in JUMP[i]:
                    if g[mid] == WHITE and g[dest] == EMPTY:
                        out.append(base + dest)
        return out

    def captures(self):
        """黑方当前所有可跳吃的走法（静止搜索用）。"""
        g = self.grid
        out = []
        for i in VALID_IDX:
            if g[i] == BLACK:
                base = i * 45
                for mid, dest in JUMP[i]:
                    if g[mid] == WHITE and g[dest] == EMPTY:
                        out.append(base + dest)
        return out

    def white_stuck(self):
        """白方是否无子可动（预备子已用完的前提由调用方保证）。"""
        g = self.grid
        for i in VALID_IDX:
            if g[i] == WHITE:
                for j in NEIGH[i]:
                    if g[j] == EMPTY:
                        return False
        return True

    # ---------- 落子 / 撤销 ----------
    def make(self, code):
        g = self.grid
        cur_old = self.current
        no_cap_old = self.no_capture_plies
        cap_old = self.white_captured
        h = self.h
        em = self.emask
        if code < 0:
            i = -code - 1
            g[i] = WHITE
            h ^= ZOB[i][WHITE]
            em &= ~(1 << i)
            self.white_reserve -= 1
            cap = -1
        else:
            a, b = divmod(code, 45)
            piece = g[a]
            g[a] = EMPTY
            g[b] = piece
            h ^= ZOB[a][piece] ^ ZOB[b][piece]
            em |= 1 << a
            em &= ~(1 << b)
            cap = CAP_MID[a][b]
            if cap >= 0 and g[cap] == WHITE:
                g[cap] = EMPTY
                h ^= ZOB[cap][WHITE]
                em |= 1 << cap
                self.white_captured = cap_old + 1
            else:
                cap = -1

        self.emask = em

        self.no_capture_plies = 0 if cap >= 0 else no_cap_old + 1

        current = WHITE if cur_old == BLACK else BLACK
        if current == WHITE and self.white_reserve == 0 and self.white_stuck():
            current = BLACK            # 白方被跳过：黑方连走
        h ^= SIDE_ZOB[cur_old] ^ SIDE_ZOB[current]
        self.current = current
        self.h = h
        rep = _fingerprint(h, self.white_reserve, self.white_captured)
        self.rep = rep
        self.counts[rep] = self.counts.get(rep, 0) + 1
        self.stack.append((code, cap, no_cap_old, cap_old, cur_old))

    def unmake(self):
        code, cap, no_cap_old, cap_old, cur_old = self.stack.pop()
        rep = self.rep
        n = self.counts[rep] - 1
        if n:
            self.counts[rep] = n
        else:
            del self.counts[rep]
        g = self.grid
        h = self.h
        em = self.emask
        if code < 0:
            i = -code - 1
            g[i] = EMPTY
            h ^= ZOB[i][WHITE]
            em |= 1 << i
            self.white_reserve += 1
        else:
            a, b = divmod(code, 45)
            piece = g[b]
            g[b] = EMPTY
            g[a] = piece
            h ^= ZOB[a][piece] ^ ZOB[b][piece]
            em &= ~(1 << a)
            em |= 1 << b
            if cap >= 0:
                g[cap] = WHITE
                h ^= ZOB[cap][WHITE]
                em &= ~(1 << cap)
        self.emask = em
        h ^= SIDE_ZOB[self.current] ^ SIDE_ZOB[cur_old]
        self.h = h
        self.current = cur_old
        self.no_capture_plies = no_cap_old
        self.white_captured = cap_old
        self.rep = _fingerprint(h, self.white_reserve, cap_old)

    # ---------- 终局 ----------
    def game_over(self, legal=None):
        """返回 (是否结束, 赢家)。赢家为 BLACK / WHITE / 0(和棋)。"""
        if self.white_captured >= WHITE_CAPTURES_TO_WIN:
            return True, BLACK
        if NO_CAPTURE_IS_WIN and self.no_capture_plies >= NO_CAPTURE_PLY_LIMIT:
            return True, BLACK
        if self.current == BLACK:
            if legal is None:
                legal = self.legal(BLACK)
            if not legal:
                return True, WHITE
        if self.repeat_limit > 0 and self.counts.get(self.rep, 0) >= self.repeat_limit:
            return True, 0
        return False, 0

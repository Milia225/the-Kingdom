# ds_eval.py
# 深度搜索（高级 AI / negamax）**专用**局面评估：黑方视角打分（正值 = 黑方有利）。
#
# 本文件是深度搜索权重的**唯一定义处**。MCTS 的评估在 mcts_eval.py，两份权重互不相干：
# 改这里的任何一个常数，MCTS 的输出不会有任何变化（反之亦然）。
# 事实（走法数、白子数、紧迫度）来自 features.py，那里不含任何权重。
#
# 评估实现层优化（历史）：把「逐点调用 board.get()」换成「预计算表 + 扁平 grid 遍历」，
#   单次评估 13.9 μs → 3.0 μs，同一 3s 时限下节点吞吐 98k → 172k n/s。
#
# 现在本文件还持有**白方目标项**：QUIET_SPACE_WEIGHT / FAKE_TRAP_WEIGHT / SPACE_*。
# 因为 negamax 只有一套分值，白方的目标必须以“负分”写进这份黑方视角的分值里。
# 把这三组权重都设为 0 即可回到“纯黑方视角”的旧行为（便于 A/B 对照）；
# 注意：只要有一个不为 0，分数就不再与旧实现逐位相同。
#
# 参数尺度参考（实测 1115 个局面的贡献大小，一项 = 1 颗白子 = 400 分）：
#   吃子 78%、危险台阶 7.5%、跳吃威胁 4.5%、机动性 2.2%、边角 1.8%、
#   安静逃路 1.3%、紧迫合计 2.7%、活动空间（本次新增）预计 2~4%。
#   也就是说：位置类项加起来也不该盖过“吃掉一颗子”，定权重时以 400 为尺度。
#
# 表里已经乘进了 EDGE_PENALTY / JUMP_THREAT_VALUE —— 如果要在运行时改这两个权重，
# 必须调用 rebuild_tables()（或在改完后重新 import 本模块），否则表是旧的。

from gotypes import Player, Point
from goboard_slow import VALID_POINTS, ADJACENCY, WHITE_CAPTURES_TO_WIN, NO_CAPTURE_PLY_LIMIT
from features import urgency

WIN_SCORE = 100000

# ===== 深度搜索专用权重（从黑方视角，正值对黑方有利）=====
CAPTURE_VALUE = 400        # 每吃一颗白子（黑方的首要目标）
MOBILITY_VALUE = 8         # 黑方每个合法走法
ESCAPE_THRESHOLD = 5       # 黑方合法走法少于该值才算真正危险
# 【B】陷阱惩罚改成“指数台阶”（原为线性 (5-mob)*500，最高只能到 -2000，
# 被“已吃 5 颗子 = +2000”完全压住）。下标 = 黑方走法数。
# 实测背景（055.sgf）：黑方吃了 5 子后机动性 4 时仍估值 +1472，直到机动性 1 才翻负。
ESCAPE_PENALTIES = (0, 6000, 3500, 1800, 800)   # mob=1/2/3/4 → -6000/-3500/-1800/-800
ESCAPE_PENALTY = 500       # 【已废弃】保留名字供 agent.py / ai_eval.py import，不再参与计分
EDGE_PENALTY = 10          # 黑子连线少（角落/边缘）时每缺一条连线
JUMP_THREAT_VALUE = 80     # 一个可跳吃机会
WHITE_PIECE_VALUE = 2      # 盘上每颗白子（包围材料）

# 【A】濒死映射：黑方**没有任何吃子手段**且只剩 ≤2 个走法时，白方再填 1~2 格就困死，
# 而在搜索里“被困死”是 -WIN_SCORE（−110000）。评估如果只给 -3500，
# “已吃 5 颗子 +2000”就会把它盖住。所以直接压到 WIN_SCORE × 比例的量级。
# 保留其余分项的差别（只是统一减去一个大常数），不破坏“哪种输法更好一点”的排序。
# 为何必须 caps==0（实测数据）：如果只看“安静走法<=1”，187 次触发里有 134 次
# 黑方还握着跳吃手——那是“假包围”，黑方一吃就破网，不能当濒死。0 = 关闭。
DEAD_MAP_RATIO = 0.5

# ===== 白方目标项（计入黑方视角 = 取负即为白方收益）=====
# 为不什么不单独写一个 evaluate_white_*：negamax 只能有一套分值，
# 两套分值互相打架搜索会失效；白方的目标必须“以负分的形式”写进同一份分值。
#
# 另外，白方最主要的两个目标——把黑方机动性压到 0（困死）、不让黑方吃子——
# 已经分别由 MOBILITY_VALUE 与 CAPTURE_VALUE/JUMP_THREAT_VALUE 表达了，
# 再单独加一份就是双重计数，所以这里只补**现有项看不到**的那一部分：

# ① 踩空逃路：黑方的走法分成“往相邻空格走（安静）”与“跳吃（进攻）”两类。
#   安静走路才是白方需要一个个堵死的空格；把两者同价会让白方误以为
#   “黑方只剩吃子着法”也是好事。这里给安静走法额外加一层权重。
QUIET_SPACE_WEIGHT = 6

# ② 假包围修正：黑方一个安静走路都没有、但还握有吃子着法时，
#   说明白方的“收网”是假的（黑方下一步就吃子），要给黑方还回一部分分。
#   量级取半颗白子，因为真正的吃子收益已由搜索/静止搜索算进去了。
#   实测只在搜索的 0.04% 叶子上触发（随机 1115 局面里 0 次），是安全网。
FAKE_TRAP_WEIGHT = 200

# ③ 活动空间（专治“合法走法不少、但被挤在边角小口袋里”）：
#   mob 只数“下一步能走几处”。黑方贴着边角、口袋只有 5~6 格时，mob 照样 7~9，
#   评估会误以为它很安全（实测这些局面给黑方 +700 ~ +4100）。
#   space = 黑方“最自由那颗子”沿空格能走到的格子数（只经空格扩展）。
#   实测分布：p50=10（截断到 10），约 22% 的局面 space<=8。
SPACE_MIN = 8          # 少于这么多格算“被挤”
SPACE_PENALTY = 60     # 每少一格扣多少（60 ≈ 0.15 颗白子；口袋 3 格 → -300）
#   精确 BFS 每次约 1.7 μs/颗子，太贵。先用“4 步邻域掩码”粗筛：
#   代理值 >= SPACE_GATE 认为肯定宽敞，直接跳过；否则才算精确值。
#   实测（真实 space<=8 为“拥挤”，359 局面）：
#     GATE=12 → 只有 12% 局面跑 BFS，抓住 47% 拥挤局面
#     GATE=14 → 23% 跑 BFS，抓住 71%（默认，性价比平衡点）
#     GATE=16 → 42% 跑 BFS，抓住 88%（评估 +67%）
SPACE_GATE = 14

# ④ 位置感知：同样大的口袋，贴在边角和围在中心，对黑方的威胁完全不同：
#   边角：白方只要 2~3 颗子就能封死（实测平均 2.3 颗），多余兵力可以去别处进攻；
#   中心：白方要贴 4~6 颗子（实测平均 4.6 颗），这些子既被绑住不能走，
#        又每颗都是黑方的跳吃目标（吃掉一颗就破网）—— 所以中心口袋要打折。
#   权重 w(deg) = CENTER_FLOOR + (1-CENTER_FLOOR) * max(0,6-deg)/4
#   实测效果（234 个拥挤局面，总扣分）：CENTER_FLOOR=0.25 时为现状的 69%，
#   按 deg 分：角(deg2)100%、边(deg3)81%、deg4 63%、deg5 44%、中心(deg8)25%
#   CENTER_FLOOR=1.0 则完全退回“只看格子数”的旧行为（便于 A/B）。
CENTER_FLOOR = 0.25

# ===== 计数紧迫度（只有深度搜索用这一份）=====
URGENCY_START = 10             # 无吃子手数超过该值开始施加紧迫度
URGENCY_MAX = 1.0
URGENCY_WHITE_WEIGHT = 90      # 满紧迫度时，黑方每多一个走法对白方的额外不利
URGENCY_SURVIVAL_WEIGHT = 900  # 满紧迫度时，逼近 100 手对黑方的额外价值

# ===== 扁平盘面编码（只用于本文件的快速路径）=====
# 与 ds_board.EMPTY / ds_board.BLACK / ds_board.WHITE 保持一致。
# 这里不 import ds_board：评估层不应该反向依赖搜索层的棋盘实现；
# 若 ds_board 将来改了编码，tests 里的等价性对拍会立刻报错。
_FLAT_EMPTY, _FLAT_BLACK, _FLAT_WHITE = 0, 1, 2

_INDEX = {p: p.row * 5 + p.col for p in VALID_POINTS}
VALID_IDX = tuple(sorted(_INDEX.values()))

# 预计算表（下标 = 扁平格号 0..44，只对 VALID_IDX 有意义）
#   _DEG_PEN[i] : 黑子停在 i 上因为连线少而付出的惩罚
#   _THREAT[i]  : 黑子在 i 时所有「可跳吃」的 (被跳过的白子格, 落点格)
_DEG_PEN = [0] * 45
_THREAT = [()] * 45
# _EDGE_W[i]：位置感知权重（千分比整数）。与 CENTER_FLOOR 绑定，改完要 rebuild_tables()
_EDGE_W = [1000] * 45


def rebuild_tables():
    """（重新）构建预计算表。

    改了 EDGE_PENALTY / JUMP_THREAT_VALUE / CENTER_FLOOR 之后要调用（或重启程序）。
    """
    global _DEG_PEN, _THREAT, _EDGE_W
    deg_pen = [0] * 45
    threat = [()] * 45
    edge_w = [1000] * 45
    floor = CENTER_FLOOR
    if floor < 0.0:
        floor = 0.0
    elif floor > 1.0:
        floor = 1.0
    for p in VALID_POINTS:
        i = _INDEX[p]
        deg = len(ADJACENCY[p])
        deg_pen[i] = max(0, 6 - deg) * EDGE_PENALTY
        # 角(deg2)≈1000、边(deg3)≈812、deg4≈625、deg5≈438、中心(deg8)=floor*1000
        edge_w[i] = int(round(1000.0 * (floor + (1.0 - floor) * max(0, 6 - deg) / 4.0)))
        jumps = []
        for nb in ADJACENCY[p]:
            # 与旧实现完全同构：沿 p→nb 方向再走一格，要求是合法点且 nb 与落点相连
            target = Point(nb.row + (nb.row - p.row), nb.col + (nb.col - p.col))
            if target in VALID_POINTS and target in ADJACENCY[nb]:
                jumps.append((_INDEX[nb], _INDEX[target]))
        threat[i] = tuple(jumps)
    _DEG_PEN = deg_pen
    _THREAT = threat
    _EDGE_W = edge_w


rebuild_tables()

# ===== 活动空间用的几何掩码（只依赖棋盘几何，与权重无关）=====
#   _NEIGHMASK[i] : i 的一步邻域（位图）
#   _MASK4[i]     : i 的 4 步邻域（位图，**不看占用**，只当粗筛代理）
_NEIGHMASK = [0] * 45
for _p in VALID_POINTS:
    _i = _INDEX[_p]
    _m = 0
    for _nb in ADJACENCY[_p]:
        _m |= 1 << _INDEX[_nb]
    _NEIGHMASK[_i] = _m

_MASK4 = [0] * 45
for _i in VALID_IDX:
    _m = 1 << _i
    _frontier = _m
    for _ in range(4):
        _nxt = 0
        _f = _frontier
        while _f:
            _low = _f & -_f
            _nxt |= _NEIGHMASK[_low.bit_length() - 1]
            _f ^= _low
        _nxt &= ~_m
        _m |= _nxt
        _frontier = _nxt
    _MASK4[_i] = _m
del _p, _i, _m, _nb, _frontier, _nxt, _f, _low


def _pocket(em: int, start: int, limit: int) -> int:
    """从 start 出发、只经空格、能到达的格子数；数到 limit 就提前退出。

    返回 min(真实活动空间, limit)。em 是空格位图（DSBoard.emask）。
    """
    seen = 1 << start
    frontier = seen
    cnt = 0
    nm = _NEIGHMASK
    while frontier:
        nxt = 0
        f = frontier
        while f:
            low = f & -f
            nxt |= nm[low.bit_length() - 1]
            f ^= low
        nxt &= em & ~seen
        if not nxt:
            return cnt
        cnt += nxt.bit_count()
        if cnt >= limit:
            return limit
        seen |= nxt
        frontier = nxt
    return cnt


def evaluate_black_advanced(board, black_legal=None):
    """从黑方视角评估局面（正值 = 黑方有利）。

    board 可以是 goboard_slow.Board（二维 Player 网格），也可以是
    ds_board.DSBoard（45 格 int 网格）。black_legal 传入时直接用它算机动性，
    避免在叶子节点重复生成走法。

    分值包含“白方目标项”（安静逃路 / 假包围 / 活动空间），不再是旧版的纯黑方视角。
    把 QUIET_SPACE_WEIGHT / FAKE_TRAP_WEIGHT / SPACE_PENALTY 置 0 可回到旧行为。
    """
    captured = board.white_captured
    if captured >= WHITE_CAPTURES_TO_WIN:
        return WIN_SCORE

    if black_legal is None:
        black_legal = board.get_legal_moves(Player.black)
    mob = len(black_legal)
    if not mob:
        return -WIN_SCORE  # 黑方被困 → 白胜

    grid = board.grid
    if grid and type(grid[0]) is list:
        # goboard_slow.Board：二维 Player 网格（只在外部脚本/对照里出现，不在搜索热路径）
        flat = [0] * 45
        em = 0
        for p, i in _INDEX.items():
            piece = grid[p.row][p.col]
            if piece is None:
                em |= 1 << i
            else:
                flat[i] = _FLAT_BLACK if piece is Player.black else _FLAT_WHITE
        grid = flat
    else:
        # DSBoard：空格位图由 make/unmake 增量维护
        em = getattr(board, 'emask', None)
        if em is None:
            em = 0
            for i in VALID_IDX:
                if grid[i] == _FLAT_EMPTY:
                    em |= 1 << i

    urg = urgency(board.no_capture_plies, URGENCY_START, NO_CAPTURE_PLY_LIMIT)

    # ---- 以下累加顺序与旧实现严格一致，保证浮点结果逐位相同 ----
    score = captured * CAPTURE_VALUE
    score += mob * MOBILITY_VALUE
    if mob < ESCAPE_THRESHOLD:
        score -= ESCAPE_PENALTIES[mob]

    score += urg * URGENCY_SURVIVAL_WEIGHT

    deg_pen = _DEG_PEN
    threat = _THREAT
    white_count = 0
    caps = 0
    black_cells = []
    for i in VALID_IDX:
        piece = grid[i]
        if piece == _FLAT_WHITE:
            white_count += 1
        elif piece == _FLAT_BLACK:
            black_cells.append(i)
            score -= deg_pen[i]
            for mid, dest in threat[i]:
                if grid[mid] == _FLAT_WHITE and grid[dest] == _FLAT_EMPTY:
                    score += JUMP_THREAT_VALUE
                    caps += 1

    # ---- 白方目标项（详见文件头部注释）----
    quiet = mob - caps              # 安静走路数：mob 里除跳吃以外的那些
    score += quiet * QUIET_SPACE_WEIGHT

    # 【A】濒死：没有任何吃子手段且只剩 ≤2 个走法 → 白方再填 1~2 格就困死
    if DEAD_MAP_RATIO and mob <= 2 and caps == 0:
        score -= int(WIN_SCORE * DEAD_MAP_RATIO)

    # ③ 活动空间：先用 4 步邻域代理粗筛，可疑时才算精确连通空域
    if SPACE_PENALTY and black_cells:
        m4 = _MASK4
        best_proxy = 0
        for i in black_cells:
            v = (m4[i] & em).bit_count() - 1
            if v > best_proxy:
                best_proxy = v
        if best_proxy < SPACE_GATE:
            # 取“命脉那颗子”（空间最大的颗）的位置权重；
            # 空间相同时取更贴边的那颗（更危险）
            space = -1
            w = 1000
            ew = _EDGE_W
            for i in black_cells:
                v = _pocket(em, i, SPACE_MIN)
                if v > space:
                    space = v
                    w = ew[i]
                elif v == space and ew[i] > w:
                    w = ew[i]
            if space < SPACE_MIN:
                score -= (SPACE_MIN - space) * SPACE_PENALTY * w // 1000
    if quiet == 0 and mob:
        score += FAKE_TRAP_WEIGHT   # 只剩吃子着法 → 白方的包围是假的

    score -= white_count * WHITE_PIECE_VALUE
    # 紧迫时，白方每多留给黑方一个走法都要额外付出代价
    score += urg * URGENCY_WHITE_WEIGHT * mob
    if mob <= 2:
        # 收网信号（黑方只剩极少走法时白方应尽快堵死）
        score -= (3 - mob) * (200 + urg * 600)
    return score

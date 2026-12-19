# goboard_slow.py
import copy
import os
import time
from gotypes import Player, Point, Move

# 对局时限（默认值）：黑白双方各自拥有 40 分钟走子时间，哪一方先超时哪一方判负
PLAYER_TIME_LIMIT = 40 * 60

# 单步限时（默认值）：每一手思考/走子的时间上限，超过判负；0 表示不限
MOVE_TIME_LIMIT = 60

# 兼容旧名字（仅保留引用，避免外部代码导入失败）
GAME_TIME_LIMIT = PLAYER_TIME_LIMIT

# 白方棋子总数固定为 23 颗：盘上先摆 8 颗，旁边 15 颗预备白子
WHITE_TOTAL_PIECES = 23
WHITE_RESERVE_DEFAULT = 15

# 重复局面判和：同一局面（position_key）出现到第 N 次即判和，0 = 不判和
DEFAULT_REPEAT_LIMIT = 3
MAX_REPEAT_LIMIT = 5

# 胜负规则常量
WHITE_CAPTURES_TO_WIN = 11     # 黑方吃掉 11 颗白子 → 黑胜
NO_CAPTURE_PLY_LIMIT = 100     # 无吃子计数上限（仅在旧规则开关打开时触发“100 手判黑胜”）

# 规则总开关：无吃子 100 手是否判黑胜。
#   False（默认，按实际对战规则）：不判终局，棋局继续，直到吃满 11 子 / 黑方被困 / 重复和。
#   需要复现旧行为做对照时，启动前设置环境变量 KINGDOM_NO_CAPTURE_WIN=1。
# 所有模块（goboard_slow / ds_board / ai_mcts / ai_advanced / 评估脚本）统一读这一个开关。
NO_CAPTURE_IS_WIN = os.environ.get(
    "KINGDOM_NO_CAPTURE_WIN", "0").strip().lower() in ("1", "true", "yes", "on")

# 定义棋盘合法点集合 (9行 x 5列)
VALID_POINTS = set()
for r in range(9):
    if r == 0 or r == 8:
        for c in [0, 2, 4]:
            VALID_POINTS.add(Point(r, c))
    elif r == 1 or r == 7:
        for c in [1, 2, 3]:
            VALID_POINTS.add(Point(r, c))
    else:  # r in 2,3,4,5,6
        for c in range(5):
            VALID_POINTS.add(Point(r, c))


def _build_adjacency():
    adj = {p: [] for p in VALID_POINTS}

    def add_edge(p1, p2):
        if p1 in VALID_POINTS and p2 in VALID_POINTS:
            adj[p1].append(p2)
            adj[p2].append(p1)

    # ================= 中间 5x5 主盘区域 =================
    # 1. 所有的横线和竖线
    for r in range(2, 7):
        for c in range(5):
            p = Point(r, c)
            if c < 4: add_edge(p, Point(r, c + 1))  # 横线
            if r < 6: add_edge(p, Point(r + 1, c))  # 竖线

    # 2. 主盘内部的斜线（根据你的精确指正，完全没有跨区块的对角线）
    # 左上角区域 (只有指向(3,1)的斜线)
    add_edge(Point(2, 0), Point(3, 1))
    add_edge(Point(2, 2), Point(3, 1))
    add_edge(Point(4, 0), Point(3, 1))
    add_edge(Point(4, 2), Point(3, 1))

    # 右上角区域 (只有指向(3,3)的斜线)
    add_edge(Point(2, 2), Point(3, 3))
    add_edge(Point(2, 4), Point(3, 3))
    add_edge(Point(4, 2), Point(3, 3))
    add_edge(Point(4, 4), Point(3, 3))

    # 左下角区域 (只有指向(5,1)的斜线)
    add_edge(Point(4, 0), Point(5, 1))
    add_edge(Point(4, 2), Point(5, 1))
    add_edge(Point(6, 0), Point(5, 1))
    add_edge(Point(6, 2), Point(5, 1))

    # 右下角区域 (只有指向(5,3)的斜线)
    add_edge(Point(4, 2), Point(5, 3))
    add_edge(Point(4, 4), Point(5, 3))
    add_edge(Point(6, 2), Point(5, 3))
    add_edge(Point(6, 4), Point(5, 3))

    # 正中心的米字格 (只有这四个点形成真正的中心X)
    # 其实上面的连入已经涵盖了这四条，但为了清晰单独列出：
    # (3,2)-(4,1), (3,2)-(4,3), (4,2)-(3,1), (4,2)-(3,3) 已经在上面连过了

    # ================= 上三角形区域 =================
    add_edge(Point(0, 0), Point(0, 2))
    add_edge(Point(0, 2), Point(0, 4))
    add_edge(Point(1, 1), Point(1, 2))
    add_edge(Point(1, 2), Point(1, 3))
    add_edge(Point(0, 2), Point(1, 2))
    add_edge(Point(1, 2), Point(2, 2))
    add_edge(Point(0, 0), Point(1, 1))
    add_edge(Point(0, 4), Point(1, 3))
    add_edge(Point(1, 1), Point(2, 2))
    add_edge(Point(1, 3), Point(2, 2))

    # ================= 下三角形区域 =================
    add_edge(Point(8, 0), Point(8, 2))
    add_edge(Point(8, 2), Point(8, 4))
    add_edge(Point(7, 1), Point(7, 2))
    add_edge(Point(7, 2), Point(7, 3))
    add_edge(Point(8, 2), Point(7, 2))
    add_edge(Point(7, 2), Point(6, 2))
    add_edge(Point(8, 0), Point(7, 1))
    add_edge(Point(8, 4), Point(7, 3))
    add_edge(Point(7, 1), Point(6, 2))
    add_edge(Point(7, 3), Point(6, 2))

    # 去重
    for p in adj:
        adj[p] = list(set(adj[p]))
    return adj


ADJACENCY = _build_adjacency()


class Board:
    def __init__(self, time_limits=None, move_limits=None,
                 repeat_limit=DEFAULT_REPEAT_LIMIT):
        """初始化棋盘。

        time_limits:  各方总限时（秒），如 {Player.black: 2400, Player.white: 2400}；
        move_limits:  各方单步限时（秒），0 表示不限单步；
        repeat_limit: 同一局面出现到第 N 次判和，0 表示不判重复和。
        """
        self.grid = [[None for _ in range(5)] for _ in range(9)]
        self.current_player = Player.black

        # 黑棋初始位置
        self.grid[2][2] = Player.black
        self.grid[6][2] = Player.black

        # 白棋初始位置（棋盘上先摆好 8 颗，其余 15 颗放在旁边作为预备白子）
        white_positions = [(3, 1), (3, 2), (3, 3), (4, 1), (4, 3), (5, 1), (5, 2), (5, 3)]
        for r, c in white_positions:
            self.grid[r][c] = Player.white

        # 规则 3/5/6：旁边还有 15 颗预备白子未上盘（8 + 15 = 23 颗）
        self.white_reserve = WHITE_RESERVE_DEFAULT
        # 本局开局的预备白子数（用于界面显示"已放/总数"）
        self.white_reserve_initial = self.white_reserve
        # 规则 7：黑棋累计吃掉的白子数量
        self.white_captured = 0
        # 胜负规则：从上一次黑方吃子至今经过的手数（双方每走一手加 1，黑方吃子清零）
        self.no_capture_plies = 0
        # 重复局面判和：同一局面出现到第 N 次即判和；0 = 不判和
        self.repeat_limit = max(0, int(repeat_limit))
        # 局面指纹缓存（do_move 会对它置空后重算，供重复判定/搜索高频调用）
        self._pos_cache = None
        # 真实对局中每个局面出现的次数，供 AI 判断"是否在来回交换"
        self.state_counts = {self.position_key(): 1}

        # 规则：黑白双方各自独立计时，只在轮到自己走棋时计时，超时判负
        self.time_limits = {Player.black: float(PLAYER_TIME_LIMIT),
                            Player.white: float(PLAYER_TIME_LIMIT)}
        for player, seconds in (time_limits or {}).items():
            self.time_limits[player] = float(seconds)
        # 单步限时：0 表示该方不限单步
        self.move_limits = {Player.black: float(MOVE_TIME_LIMIT),
                            Player.white: float(MOVE_TIME_LIMIT)}
        for player, seconds in (move_limits or {}).items():
            self.move_limits[player] = float(seconds)
        self.times = dict(self.time_limits)
        self._turn_start = time.time()   # 当前行棋方本手开始计时的时刻
        self._clock_running = True
        self._timeout = None             # 已判定的超时信息（终局后仍保留）

    def get(self, point: Point):
        return self.grid[point.row][point.col]

    def is_on_board(self, point: Point):
        return point in VALID_POINTS

    def get_legal_moves(self, player: Player):
        moves = []

        # 规则 6：预备的 15 颗白子没有用完时，白棋不能移动盘上的棋子，
        # 每回合只能从旁边拿 1 颗放到任意空交叉点上（规则 5）
        if player == Player.white and self.white_reserve > 0:
            for point in VALID_POINTS:
                if self.get(point) is None:
                    moves.append(Move(place=point))
            return moves

        for point in VALID_POINTS:
            if self.get(point) != player:
                continue

            for neighbor in ADJACENCY[point]:
                # 1. 自由移动一步（沿线走一格）
                if self.get(neighbor) is None:
                    moves.append(Move(point, neighbor))

                # 2. 黑棋跳吃：沿棋盘连线（横、竖、对角线均可）跳过相邻白子，
                #    落到同一直线方向上其后的空点
                elif player == Player.black and self.get(neighbor) == Player.white:
                    dr = neighbor.row - point.row
                    dc = neighbor.col - point.col
                    target = Point(neighbor.row + dr, neighbor.col + dc)
                    if self.is_on_board(target) and self.get(target) is None:
                        # 确保跳吃落点与被跳过的白子之间有连线（即沿同一直线跳）
                        if target in ADJACENCY[neighbor]:
                            moves.append(Move(point, target))
        return moves

    def do_move(self, move: Move):
        # 落子前先把行棋方这一手用掉的时间结算进它的剩余时间
        self._settle_clock()

        captured = False
        if move.is_placement:
            # 规则 5：白方从旁边的预备白子中拿 1 颗放到交叉点上
            self.grid[move.place.row][move.place.col] = Player.white
            self.white_reserve -= 1
        else:
            p_start = move.start
            p_end = move.end

            piece = self.get(p_start)
            self.grid[p_start.row][p_start.col] = None
            self.grid[p_end.row][p_end.col] = piece

            dr = p_end.row - p_start.row
            dc = p_end.col - p_start.col
            # 规则 4/5：黑棋跳吃，被跳过的白子将被吃拿到旁边
            # 跳吃是沿同一直线跨两格：横、竖 (2,0)/(0,2) 或对角线 (2,2)/(2,-2)；
            # 最上/最下横线上点距为 4 列，如 (0,0)→(0,4)，同样属于跳吃
            if piece == Player.black and (abs(dr), abs(dc)) in [(2, 0), (0, 2), (2, 2), (0, 4)]:
                mid_r = (p_start.row + p_end.row) // 2
                mid_c = (p_start.col + p_end.col) // 2
                if self.grid[mid_r][mid_c] == Player.white:
                    self.grid[mid_r][mid_c] = None
                    self.white_captured += 1
                    captured = True

        # 无吃子计数：黑方吃子则清零，否则累加
        if captured:
            self.no_capture_plies = 0
        else:
            self.no_capture_plies += 1

        self.current_player = self.current_player.other

        # 换手后的跳过处理：白方预备子已用完且盘上白子无子可动时，
        # 跳过白方这一手（不判负，黑方继续走）
        guard = 0
        while guard < 2 + 2 * NO_CAPTURE_PLY_LIMIT:
            guard += 1
            if (self.current_player == Player.white
                    and self.white_reserve == 0
                    and not self.get_legal_moves(Player.white)):
                self.current_player = Player.black
                continue
            break

        # 记录局面出现次数（供 AI 识别重复/循环）
        if not hasattr(self, 'state_counts'):
            self.state_counts = {}
        self._pos_cache = None
        k = self.position_key()
        self.state_counts[k] = self.state_counts.get(k, 0) + 1

    def position_key(self):
        """局面指纹（供重复/循环判定与 AI 使用）：盘面 + 行棋方 + 预备子 + 吃子数。

        注意：这里**不能**把 no_capture_plies 算进去 —— 它每手必变（+1 或清零），
        一旦入指纹，同一个盘面就永远算不出同一个键，重复判定会全部失效。
        """
        if self._pos_cache is None:
            self._pos_cache = (tuple(tuple(row) for row in self.grid),
                              self.current_player, self.white_reserve,
                              self.white_captured)
        return self._pos_cache

    def repeat_count(self, key):
        """该局面在本局中出现过多少次。"""
        return getattr(self, 'state_counts', {}).get(key, 0)

    # ================= 计时（黑白各自独立 40 分钟） =================
    def _settle_clock(self):
        """把当前行棋方已经用掉的时间结算进它的剩余时间。"""
        if not self._clock_running:
            return
        now = time.time()
        used = now - self._turn_start
        if used > 0:
            self.times[self.current_player] -= used
        self._turn_start = now

    def stop_clock(self):
        """终局/复盘时停止计时，先把已用时间结算掉。"""
        self._settle_clock()
        self._clock_running = False

    def restart_clock(self):
        """悔棋、新建对局后，从当前时刻重新为行棋方计时（同时清除超时判定）。"""
        self._turn_start = time.time()
        self._clock_running = True
        self._timeout = None

    def is_clock_running(self):
        """计时是否正在进行。"""
        return self._clock_running

    def remaining_seconds(self, player: Player):
        """某一方的剩余秒数（可能为负）。只有轮到该方走棋时它的时间才流逝。"""
        if self._clock_running and player == self.current_player:
            return self.times[player] - (time.time() - self._turn_start)
        return self.times[player]

    def used_seconds(self, player: Player):
        """某一方已用掉的秒数。"""
        return self.time_limits[player] - max(0.0, self.remaining_seconds(player))

    def move_elapsed(self):
        """当前行棋方这一手已经用掉的秒数。"""
        if not self._clock_running:
            return 0.0
        return max(0.0, time.time() - self._turn_start)

    def move_remaining(self, player: Player = None):
        """某一方这一手的剩余秒数；该方不限单步时返回 float('inf')。"""
        if player is None:
            player = self.current_player
        limit = self.move_limits[player]
        if limit <= 0:
            return float('inf')
        if player == self.current_player and self._clock_running:
            return limit - self.move_elapsed()
        return limit

    def timeout_info(self):
        """返回 (超时的一方, 'total' 总限时 / 'move' 单步限时)；无人超时返回 None。

        一旦判定超时就记住（缓存在 self._timeout），这样终局停表之后
        is_game_over 仍然会报告同一结果。
        """
        cached = getattr(self, '_timeout', None)
        if cached is not None:
            return cached
        for player in (Player.black, Player.white):
            if self.remaining_seconds(player) <= 0:
                self._timeout = (player, 'total')
                return self._timeout
        current = self.current_player
        if (self._clock_running and self.move_limits[current] > 0
                and self.move_elapsed() > self.move_limits[current]):
            self._timeout = (current, 'move')
            return self._timeout
        return None

    def timeout_loser(self):
        """返回超时（总限时或单步限时用尽）的一方；无人超时返回 None。"""
        info = self.timeout_info()
        return info[0] if info else None

    def timeout_reason(self):
        """超时原因：'total' / 'move'；未超时返回 None。"""
        info = self.timeout_info()
        return info[1] if info else None

    def is_timeout(self):
        """是否有任意一方的限时已经用尽。"""
        return self.timeout_info() is not None

    def is_game_over(self, current_legal=None, check_clock=True):
        """判断胜负。返回 (是否结束, 赢家)。

        胜负规则：
        - 白胜：黑方无任何合法走法（既不能跳吃也不能移动）。
        - 黑胜：黑方吃掉 11 颗白子。
        - 黑胜（仅 NO_CAPTURE_IS_WIN=True 的旧规则）：连续 100 手黑方无吃子且黑方仍可走子；
          默认关闭，按实际对战规则不判终局。
        - 和棋：同一局面出现次数达到 repeat_limit（默认 3 次），且 repeat_limit > 0。
        - 超时：哪一方的总限时或单步限时先用尽，该方判负。

        current_legal: 可选，传入当前行棋方的合法走法，避免重复计算（搜索中使用）。
        check_clock: 搜索/模拟中可设为 False，不按真实时间判超时。
        """
        if check_clock:
            info = self.timeout_info()
            if info is not None:
                return True, info[0].other

        if self.white_captured >= WHITE_CAPTURES_TO_WIN:
            return True, Player.black

        if NO_CAPTURE_IS_WIN and self.no_capture_plies >= NO_CAPTURE_PLY_LIMIT:
            return True, Player.black

        if self.current_player == Player.black:
            if current_legal is None:
                current_legal = self.get_legal_moves(Player.black)
            if not current_legal:
                return True, Player.white

        # 重复局面判和：放在胜负条件之后，避免抢吃掉子/困死这类真胜负
        if self.repeat_limit > 0:
            if self.repeat_count(self.position_key()) >= self.repeat_limit:
                return True, None

        return False, None

    def clone(self):
        new_board = Board(time_limits=self.time_limits,
                          move_limits=self.move_limits,
                          repeat_limit=self.repeat_limit)
        new_board.grid = copy.deepcopy(self.grid)
        new_board.current_player = self.current_player
        new_board.white_reserve = self.white_reserve
        new_board.white_reserve_initial = getattr(self, 'white_reserve_initial',
                                                  WHITE_RESERVE_DEFAULT)
        new_board.white_captured = self.white_captured
        new_board.no_capture_plies = self.no_capture_plies
        new_board.repeat_limit = self.repeat_limit
        new_board.state_counts = dict(getattr(self, 'state_counts', {}))
        new_board._pos_cache = None
        # 保持与原始对局相同的计时状态（搜索克隆不重置双方用时）
        new_board.copy_clock_from(self)
        return new_board

    def copy_clock_from(self, other: "Board"):
        """复制另一块棋盘的计时状态（供克隆/搜索使用）。"""
        self.time_limits = dict(other.time_limits)
        self.move_limits = dict(other.move_limits)
        self.times = dict(other.times)
        self._turn_start = other._turn_start
        self._clock_running = other._clock_running
        self._timeout = None

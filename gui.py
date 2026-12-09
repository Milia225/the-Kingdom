# gui.py
"""图形界面：主菜单 → 对局设置 → 棋盘。

三个界面都是嵌在同一个 Tk 根窗口里的 Frame，由 KingdomApp 负责切换。
因此一局棋结束（或中途）可以随时返回主菜单，重新创建对局：换边、换难度、
改时限都只需要重新进入设置界面，不必重启程序。
"""

import math
import os
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from gotypes import Player, Point, Move
from goboard_slow import Board, VALID_POINTS, WHITE_RESERVE_DEFAULT
from agent import select_move
from sgf import SGFGame, result_for_winner
from matchconfig import (MatchConfig, SideConfig, HUMAN, DEEP_SEARCH, MCTS, CNN,
                         PLAYER_TYPES, DIFFICULTIES, DEFAULT_DIFFICULTY,
                         CNN_DIFFICULTY_CODES,
                         MAX_TOTAL_MINUTES, MAX_MOVE_SECONDS,
                         default_match_config, parse_int)
from goboard_slow import MAX_REPEAT_LIMIT
from cnn.ai import CNN_LEVEL_DESCRIPTIONS, resolve_model_path

# 棋谱统一保存目录：工程根目录下的 cleanqipu
RECORD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cleanqipu')

# 各等级 AI 每手思考时间的上限（秒）；实际还会被单步/总限时压缩
AI_BASE_TIME = {
    'beginner': 0.2, 'advanced': 4.0, 'mcts': 2.0,
    'cnn_basic': 0.4, 'cnn_advanced': 1.2, 'cnn_master': 2.5,
}

CLOCK_TICK_MS = 250


def format_mmss(seconds):
    seconds = max(0, int(seconds))
    m, s = divmod(seconds, 60)
    return f"{m:02d}:{s:02d}"


def side_name(player):
    return "黑方(国王)" if player == Player.black else "白方(大臣)"


def short_side_name(player):
    return "黑方" if player == Player.black else "白方"


def repeat_rule_text(limit):
    """对局信息栏里的规则说明。"""
    if limit and limit > 0:
        return f"规则：同一局面出现 {limit} 次判和"
    return "规则：不判重复和（仅按 11 子 / 100 手 / 困死判胜负）"


# ======================================================================
#  主菜单
# ======================================================================
class MenuScreen(tk.Frame):
    """游戏主菜单：创建游戏 / 退出。"""

    def __init__(self, master, app):
        super().__init__(master, bg="#20303A")
        self.app = app

        tk.Label(self, text="国 王 与 大 臣 棋", font=("Microsoft YaHei", 34, "bold"),
                 fg="#F5DEB3", bg="#20303A").pack(pady=(120, 10))
        tk.Label(self, text="The Kingdom · 人类对 AI · 深度搜索 / 蒙特卡洛 / CNN · 人类对局",
                 font=("Microsoft YaHei", 14), fg="#9FB6C1", bg="#20303A").pack(pady=(0, 60))

        for text, command in (("创建游戏", self.app.show_setup),
                              ("退出游戏", self.app.quit_app)):
            tk.Button(self, text=text, font=("Microsoft YaHei", 17),
                      width=16, pady=10, bg="#E8C07A", fg="#20303A",
                      activebackground="#F3D69B", relief=tk.RAISED, bd=2,
                      command=command).pack(pady=12)

        tk.Label(self, text="点击“创建游戏”进入对局设置：可分别设置黑（国王）、白（大臣）"
                            "两方的操作者（含 CNN AI）、AI 难度、总限时与单步限时。",
                 font=("Microsoft YaHei", 11), fg="#7E96A1", bg="#20303A",
                 wraplength=720, justify=tk.CENTER).pack(side=tk.BOTTOM, pady=30)


# ======================================================================
#  对局设置界面
# ======================================================================
class SetupScreen(tk.Frame):
    """创建游戏时的详细设置：左半边白方，右半边黑方（国王）。"""

    def __init__(self, master, app, config=None):
        super().__init__(master, bg="#F4F1EA")
        self.app = app
        config = config or default_match_config()

        tk.Label(self, text="创建游戏 · 对局设置", font=("Microsoft YaHei", 22, "bold"),
                 bg="#F4F1EA", fg="#20303A").pack(pady=(22, 4))
        tk.Label(self, text="左半边设置白方（大臣），右半边设置黑方（国王）。",
                 font=("Microsoft YaHei", 11), bg="#F4F1EA", fg="#5B6B73").pack(pady=(0, 14))

        body = tk.Frame(self, bg="#F4F1EA")
        body.pack(fill=tk.X, padx=18)
        body.columnconfigure(0, weight=1, uniform="side")
        body.columnconfigure(1, weight=1, uniform="side")

        self.widgets = {}
        white_frame = self._build_side(body, Player.white, "白方（大臣）设置", config.white)
        white_frame.grid(row=0, column=0, sticky="new", padx=(0, 12))
        black_frame = self._build_side(body, Player.black, "黑方（国王）设置", config.black)
        black_frame.grid(row=0, column=1, sticky="new", padx=(12, 0))

        # ================= 全局规则：重复局面判和 =================
        rule_frame = tk.LabelFrame(self, text="全局规则", font=("Microsoft YaHei", 13, "bold"),
                                   bg="#F4F1EA", fg="#20303A", padx=18, pady=10)
        rule_frame.pack(fill=tk.X, padx=18, pady=(14, 0))
        tk.Label(rule_frame, text="同一局面（盘面 + 行棋方 + 预备子 + 吃子数）出现次数达到",
                 font=("Microsoft YaHei", 12), bg="#F4F1EA", fg="#20303A"
                 ).pack(side=tk.LEFT)
        self.repeat_var = tk.StringVar(value=str(config.repeat_limit))
        tk.Spinbox(rule_frame, from_=0, to=MAX_REPEAT_LIMIT, width=5,
                   textvariable=self.repeat_var, font=("Microsoft YaHei", 11)
                   ).pack(side=tk.LEFT, padx=6)
        tk.Label(rule_frame, text="次即判和（0 = 不判和）",
                 font=("Microsoft YaHei", 12), bg="#F4F1EA", fg="#20303A"
                 ).pack(side=tk.LEFT)

        # ================= CNN 模型权重（任一方选 CNN AI 时显示） =================
        self.cnn_frame = tk.LabelFrame(
            self, text="CNN 模型（仅 CNN AI 使用）",
            font=("Microsoft YaHei", 13, "bold"),
            bg="#F4F1EA", fg="#20303A", padx=18, pady=10)
        self.cnn_model_var = tk.StringVar(value=config.cnn_model_path)
        model_bar = tk.Frame(self.cnn_frame, bg="#F4F1EA")
        model_bar.pack(fill=tk.X)
        tk.Label(model_bar, text="权重文件：", font=("Microsoft YaHei", 12),
                 bg="#F4F1EA", fg="#20303A").pack(side=tk.LEFT)
        tk.Entry(model_bar, textvariable=self.cnn_model_var,
                 font=("Microsoft YaHei", 11), width=52).pack(side=tk.LEFT, padx=6)
        tk.Button(model_bar, text="浏览…", font=("Microsoft YaHei", 11),
                  command=self._choose_cnn_model).pack(side=tk.LEFT)
        default_path = resolve_model_path()
        tk.Label(self.cnn_frame,
                 text=f"留空则自动查找：{default_path}（可用 python cnn/train.py 训练）",
                 font=("Microsoft YaHei", 10), bg="#F4F1EA", fg="#6B7B83",
                 anchor=tk.W).pack(fill=tk.X, pady=(6, 0))
        self._sync_cnn_row()

        button_bar = tk.Frame(self, bg="#F4F1EA")
        button_bar.pack(fill=tk.X, pady=18)
        tk.Button(button_bar, text="开始对局", font=("Microsoft YaHei", 14),
                  width=14, pady=6, bg="#2E7D5B", fg="white",
                  activebackground="#37996F", activeforeground="white",
                  relief=tk.RAISED, bd=2, command=self.start_game).pack(side=tk.LEFT, padx=30)
        tk.Button(button_bar, text="返回主菜单", font=("Microsoft YaHei", 13),
                  width=12, pady=6, command=self.app.show_menu).pack(side=tk.RIGHT, padx=30)


    # ------------------------------------------------------------------
    def _build_side(self, master, player, title, cfg):
        frame = tk.LabelFrame(master, text=title, font=("Microsoft YaHei", 14, "bold"),
                              bg="#F4F1EA", fg="#20303A", padx=18, pady=14)
        frame.columnconfigure(1, weight=1)

        def add_label(text, row):
            tk.Label(frame, text=text, font=("Microsoft YaHei", 12), bg="#F4F1EA",
                     fg="#20303A", anchor=tk.W).grid(row=row, column=0,
                                                    sticky="w", pady=9, padx=(0, 10))

        add_label("此方玩家：", 0)
        player_combo = ttk.Combobox(frame, values=list(PLAYER_TYPES),
                                    state="readonly", width=16)
        player_combo.set(cfg.player_type)
        player_combo.grid(row=0, column=1, sticky="ew", pady=9)

        add_label("此方 AI 难度：", 1)
        difficulty_combo = ttk.Combobox(frame, state="disabled", width=16)
        difficulty_combo.grid(row=1, column=1, sticky="ew", pady=9)

        add_label("此方总限时（分钟）：", 2)
        total_var = tk.StringVar(value=str(cfg.total_minutes))
        tk.Spinbox(frame, from_=1, to=MAX_TOTAL_MINUTES, increment=5, width=16,
                   textvariable=total_var, font=("Microsoft YaHei", 11)
                   ).grid(row=2, column=1, sticky="ew", pady=9)

        add_label("此方单步限时（秒，0=不限）：", 3)
        move_var = tk.StringVar(value=str(cfg.move_seconds))
        tk.Spinbox(frame, from_=0, to=MAX_MOVE_SECONDS, increment=5, width=16,
                   textvariable=move_var, font=("Microsoft YaHei", 11)
                   ).grid(row=3, column=1, sticky="ew", pady=9)

        hint = tk.Label(frame, text="", font=("Microsoft YaHei", 10), bg="#F4F1EA",
                        fg="#6B7B83", justify=tk.LEFT, anchor="nw", wraplength=330)
        hint.grid(row=4, column=0, columnspan=2, sticky="we", pady=(12, 0))

        self.widgets[player] = {
            'player_type': player_combo,
            'difficulty': difficulty_combo,
            'total': total_var,
            'move': move_var,
            'hint': hint,
        }
        player_combo.bind("<<ComboboxSelected>>",
                          lambda event, p=player: self._sync_difficulty(p))
        self._sync_difficulty(player)
        return frame

    def _sync_difficulty(self, player):
        """按所选玩家类型决定"AI 难度"是否可用，并同步 CNN 权重输入行。"""
        widget = self.widgets[player]
        player_type = widget['player_type'].get()
        options = DIFFICULTIES.get(player_type, ())

        if options:
            widget['difficulty'].config(state="readonly", values=list(options))
            if widget['difficulty'].get() not in options:
                default = ("高级" if player_type == CNN else DEFAULT_DIFFICULTY)
                widget['difficulty'].set(
                    default if default in options else options[0])
        else:
            widget['difficulty'].set("")
            widget['difficulty'].config(state="disabled", values=[])

        widget['hint'].config(text=self._hint_text(
            player, player_type, options, widget['difficulty'].get()))
        self._sync_cnn_row()

    def _sync_cnn_row(self):
        """只有任一方选择 CNN AI 时才显示权重文件输入行。"""
        if not hasattr(self, 'cnn_frame'):
            return  # _build_side 期间本行尚未创建
        use_cnn = any(
            self.widgets.get(p) and self.widgets[p]['player_type'].get() == CNN
            for p in (Player.white, Player.black))
        if use_cnn:
            self.cnn_frame.pack(fill=tk.X, padx=18, pady=(14, 0))
        else:
            self.cnn_frame.pack_forget()

    def _choose_cnn_model(self):
        path = filedialog.askopenfilename(
            title="选择 CNN 模型权重",
            filetypes=[("PyTorch 权重", "*.pt *.pth"), ("所有文件", "*.*")],
            parent=self)
        if path:
            self.cnn_model_var.set(path)

    @staticmethod
    def _hint_text(player, player_type, options, difficulty=""):
        name = short_side_name(player)
        if player_type == HUMAN:
            body = f"{name}由人类玩家点击棋盘走子。总限时或单步限时用尽，该方判负。"
        elif player_type == CNN:
            level = CNN_DIFFICULTY_CODES.get(difficulty, 'cnn_advanced')
            body = (f"CNN AI 难度：{'、'.join(options)}，当前“{difficulty}”。\n"
                    f"{CNN_LEVEL_DESCRIPTIONS[level]}\n"
                    f"三档共用同一份权重，可在下方选择模型文件。")
        elif options:
            body = (f"{player_type}，可在上方选择难度：{'、'.join(options)}。\n"
                    f"AI 思考时间会自动压缩到单步限时之内。")
        else:
            body = f"{player_type}没有细分难度，因此“AI 难度”一项为空。"
        return body

    # ------------------------------------------------------------------
    def _collect(self, player):
        widget = self.widgets[player]
        name = short_side_name(player)
        player_type = widget['player_type'].get()
        options = DIFFICULTIES.get(player_type, ())

        difficulty = ""
        if options:
            difficulty = widget['difficulty'].get()
            if difficulty not in options:
                raise ValueError(f"{name}：请为该 AI 选择难度。")

        total_minutes = parse_int(widget['total'].get(),
                                  f"{name}总限时（分钟）", 1, MAX_TOTAL_MINUTES)
        move_seconds = parse_int(widget['move'].get(),
                                 f"{name}单步限时（秒）", 0, MAX_MOVE_SECONDS)
        if move_seconds and move_seconds > total_minutes * 60:
            raise ValueError(f"{name}：单步限时不能超过总限时。")

        return SideConfig(player_type=player_type, difficulty=difficulty,
                          total_minutes=total_minutes, move_seconds=move_seconds)

    def start_game(self):
        try:
            repeat_limit = parse_int(self.repeat_var.get(),
                                     "重复局面判和次数", 0, MAX_REPEAT_LIMIT)
            config = MatchConfig(white=self._collect(Player.white),
                                 black=self._collect(Player.black),
                                 repeat_limit=repeat_limit,
                                 cnn_model_path=self.cnn_model_var.get().strip())
            if config.uses_cnn:
                resolve_model_path(config.cnn_model_path, must_exist=True)
        except (ValueError, FileNotFoundError) as exc:
            messagebox.showerror("设置不正确", str(exc), parent=self)
            return
        self.app.start_game(config)


# ======================================================================
#  棋盘（对局界面）
# ======================================================================
class GameScreen(tk.Frame):
    CANVAS_WIDTH = 420
    CANVAS_HEIGHT = 620
    BG_COLOR = "#CFA065"
    BORDER_COLOR = "#5A3A22"
    LINE_COLOR = "black"

    def __init__(self, master, app, config):
        super().__init__(master, bg="#F0F0F0")
        self.app = app
        self.root = app.root
        self.config = config

        # 网格参数（STEP * 8 行 + 上下留白 = 画布高度，保证整盘能完整显示）
        self.STEP = 52
        self.CENTER_X = self.CANVAS_WIDTH // 2
        self.CENTER_Y = self.CANVAS_HEIGHT // 2 + 10
        self.START_Y = self.CENTER_Y - 4 * self.STEP
        self.RADIUS = 13

        # 核心状态
        self.board = self.make_board(config)
        self.selected_point = None
        self.history = []
        self._ai_after_id = None
        self._ai_generation = 0
        self._ai_results = queue.Queue()   # AI 线程 -> 主线程的结果队列
        self._clock_after_id = None
        self._game_result_shown = False

        # 棋谱（SGF）与复盘状态
        self.game_record = SGFGame.new_game(config)
        self.replay_record = None
        self.replay_index = -1

        self._build_widgets()
        self._refresh_move_list()
        self.refresh()

        # 设置界面里花的时间不计入任何一方的走子时间
        self.board.restart_clock()
        self.start_clock()
        self.maybe_ai_move()

    # ------------------------------------------------------------------
    @staticmethod
    def make_board(config):
        """按对局配置构造初始棋盘（含双方时限）。"""
        return Board(**config.board_kwargs())

    def _build_widgets(self):
        # ================= 顶部按钮区域 =================
        button_frame = tk.Frame(self, bg="#F0F0F0")
        button_frame.pack(fill=tk.X, pady=(6, 2))

        for text, command in (("返回主菜单", self.back_to_menu),
                              ("重新开始", self.reset_game),
                              ("悔棋", self.undo_move),
                              ("保存棋谱", self.save_sgf),
                              ("查看棋谱", self.show_sgf),
                              ("加载棋谱", self.load_sgf)):
            tk.Button(button_frame, text=text, font=("Microsoft YaHei", 11),
                      command=command).pack(side=tk.LEFT, padx=6)

        # ================= 对局信息（双方设置） =================
        info_frame = tk.Frame(self, bg="#E8E2D6")
        info_frame.pack(fill=tk.X, padx=8, pady=(2, 2))
        black_line, white_line = self.config.summary_lines()
        self.black_info_var = tk.StringVar(value=black_line)
        self.white_info_var = tk.StringVar(value=white_line)
        tk.Label(info_frame, textvariable=self.black_info_var,
                 font=("Microsoft YaHei", 10, "bold"), fg="#1F1F1F", bg="#E8E2D6",
                 anchor=tk.W, padx=8).pack(fill=tk.X)
        tk.Label(info_frame, textvariable=self.white_info_var,
                 font=("Microsoft YaHei", 10, "bold"), fg="#1F1F1F", bg="#E8E2D6",
                 anchor=tk.W, padx=8).pack(fill=tk.X)
        self.rule_info_var = tk.StringVar(value=repeat_rule_text(self.config.repeat_limit))
        tk.Label(info_frame, textvariable=self.rule_info_var,
                 font=("Microsoft YaHei", 10), fg="#4A4A4A", bg="#E8E2D6",
                 anchor=tk.W, padx=8).pack(fill=tk.X)

        # ================= 黑白双方计时条 =================
        clock_frame = tk.Frame(self, bg="#1F1F1F")
        clock_frame.pack(fill=tk.X, padx=8, pady=(0, 4))

        self.black_clock_var = tk.StringVar(value="黑方(国王)")
        self.white_clock_var = tk.StringVar(value="白方(大臣)")

        self.lbl_black_clock = tk.Label(
            clock_frame, textvariable=self.black_clock_var,
            font=("Microsoft YaHei", 10, "bold"), fg="#FFFFFF", bg="#1F1F1F",
            anchor=tk.W, padx=8, pady=4)
        self.lbl_black_clock.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.lbl_white_clock = tk.Label(
            clock_frame, textvariable=self.white_clock_var,
            font=("Microsoft YaHei", 10, "bold"), fg="#FFFFFF", bg="#1F1F1F",
            anchor=tk.E, padx=8, pady=4)
        self.lbl_white_clock.pack(side=tk.RIGHT, fill=tk.X, expand=True)

        # ================= 棋盘 + 右侧棋谱面板 =================
        body = tk.Frame(self)
        body.pack()
        self.canvas = tk.Canvas(body, width=self.CANVAS_WIDTH,
                                height=self.CANVAS_HEIGHT, bg=self.BG_COLOR)
        self.canvas.pack(side=tk.LEFT)

        panel = tk.Frame(body, width=260, height=self.CANVAS_HEIGHT)
        panel.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))
        panel.pack_propagate(False)
        tk.Label(panel, text="棋谱（SGF 记法）",
                 font=("Microsoft YaHei", 12, "bold")).pack(anchor=tk.W, pady=(5, 3))
        list_frame = tk.Frame(panel)
        list_frame.pack(fill=tk.BOTH, expand=True)
        scrollbar = tk.Scrollbar(list_frame, orient=tk.VERTICAL)
        self.move_listbox = tk.Listbox(list_frame, width=26, font=("Consolas", 11),
                                       yscrollcommand=scrollbar.set)
        scrollbar.config(command=self.move_listbox.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.move_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        replay_frame = tk.Frame(panel)
        replay_frame.pack(fill=tk.X, pady=5)
        self.btn_prev = tk.Button(replay_frame, text="上一步", font=("Arial", 10),
                                  command=self.replay_prev, state=tk.DISABLED)
        self.btn_prev.pack(side=tk.LEFT, padx=2)
        self.btn_next = tk.Button(replay_frame, text="下一步", font=("Arial", 10),
                                  command=self.replay_next, state=tk.DISABLED)
        self.btn_next.pack(side=tk.LEFT, padx=2)
        self.btn_exit_replay = tk.Button(replay_frame, text="退出复盘",
                                         font=("Arial", 10),
                                         command=self.exit_replay, state=tk.DISABLED)
        self.btn_exit_replay.pack(side=tk.LEFT, padx=2)

        self.canvas.bind("<Button-1>", self.on_canvas_click)

    # ------------------------------------------------------------------
    #  绘图
    # ------------------------------------------------------------------
    def get_xy(self, row, col):
        x = self.CENTER_X + (col - 2) * self.STEP
        y = self.START_Y + row * self.STEP
        return x, y

    def get_row_col(self, x, y):
        col = round((x - self.CENTER_X) / self.STEP + 2)
        row = round((y - self.START_Y) / self.STEP)
        return row, col

    def draw_board_lines(self):
        self.canvas.delete("all")
        lw = 3

        self.canvas.create_rectangle(25, 26, self.CANVAS_WIDTH - 25,
                                     self.CANVAS_HEIGHT - 26,
                                     outline=self.BORDER_COLOR, width=5)

        for r in range(2, 7):
            self.canvas.create_line(*self.get_xy(r, 0), *self.get_xy(r, 4),
                                    fill=self.LINE_COLOR, width=lw)
        for c in range(0, 5):
            self.canvas.create_line(*self.get_xy(2, c), *self.get_xy(6, c),
                                    fill=self.LINE_COLOR, width=lw)

        self.canvas.create_line(*self.get_xy(2, 0), *self.get_xy(6, 4),
                                fill=self.LINE_COLOR, width=lw)
        self.canvas.create_line(*self.get_xy(2, 4), *self.get_xy(6, 0),
                                fill=self.LINE_COLOR, width=lw)

        self.canvas.create_line(*self.get_xy(2, 2), *self.get_xy(4, 0),
                                fill=self.LINE_COLOR, width=lw)
        self.canvas.create_line(*self.get_xy(2, 2), *self.get_xy(4, 4),
                                fill=self.LINE_COLOR, width=lw)
        self.canvas.create_line(*self.get_xy(6, 2), *self.get_xy(4, 0),
                                fill=self.LINE_COLOR, width=lw)
        self.canvas.create_line(*self.get_xy(6, 2), *self.get_xy(4, 4),
                                fill=self.LINE_COLOR, width=lw)

        self.canvas.create_line(*self.get_xy(0, 2), *self.get_xy(8, 2),
                                fill=self.LINE_COLOR, width=lw)

        self.canvas.create_line(*self.get_xy(0, 0), *self.get_xy(0, 4),
                                fill=self.LINE_COLOR, width=lw)
        self.canvas.create_line(*self.get_xy(0, 0), *self.get_xy(2, 2),
                                fill=self.LINE_COLOR, width=lw)
        self.canvas.create_line(*self.get_xy(0, 4), *self.get_xy(2, 2),
                                fill=self.LINE_COLOR, width=lw)
        self.canvas.create_line(*self.get_xy(1, 1), *self.get_xy(1, 3),
                                fill=self.LINE_COLOR, width=lw)

        self.canvas.create_line(*self.get_xy(8, 0), *self.get_xy(8, 4),
                                fill=self.LINE_COLOR, width=lw)
        self.canvas.create_line(*self.get_xy(8, 0), *self.get_xy(6, 2),
                                fill=self.LINE_COLOR, width=lw)
        self.canvas.create_line(*self.get_xy(8, 4), *self.get_xy(6, 2),
                                fill=self.LINE_COLOR, width=lw)
        self.canvas.create_line(*self.get_xy(7, 1), *self.get_xy(7, 3),
                                fill=self.LINE_COLOR, width=lw)

        if self.replay_mode:
            total = len(self.replay_record.moves)
            turn_text = (f"复盘模式: 第 {self.replay_index + 1} / {total} 步"
                         if total else "复盘模式: 初始局面")
            info_text = ""
        else:
            current = self.board.current_player
            if current == Player.black:
                turn_text = "黑方(国王) 行棋"
            elif self.board.white_reserve > 0:
                turn_text = "白方(大臣) 布置阶段"
            else:
                turn_text = "白方(大臣) 行棋"
            if not self.config.is_human(current):
                turn_text += "（AI 思考中…）"
            info_text = (f"已吃白子: {self.board.white_captured} / 11"
                         f"    预备白子: {self.board.white_reserve} / "
                         f"{getattr(self.board, 'white_reserve_initial', WHITE_RESERVE_DEFAULT)}")
        self.canvas.create_text(self.CENTER_X, 52, text=turn_text,
                                font=("Microsoft YaHei", 14, "bold"),
                                fill=self.BORDER_COLOR)
        if info_text:
            self.canvas.create_text(self.CENTER_X, 76, text=info_text,
                                    font=("Microsoft YaHei", 11),
                                    fill=self.BORDER_COLOR)

    def draw_pieces(self):
        for r in range(9):
            for c in range(5):
                piece = self.board.grid[r][c]
                if piece is not None:
                    x, y = self.get_xy(r, c)
                    color = "black" if piece == Player.black else "white"
                    outline = "red" if self.selected_point == Point(r, c) else color
                    outline_width = 3 if self.selected_point == Point(r, c) else 1

                    self.canvas.create_oval(
                        x - self.RADIUS, y - self.RADIUS,
                        x + self.RADIUS, y + self.RADIUS,
                        fill=color, outline=outline, width=outline_width,
                        tags="piece")

    def refresh(self):
        self.draw_board_lines()
        self.draw_pieces()
        self._update_clock_labels()
        self.update_idletasks()

    # ------------------------------------------------------------------
    #  计时显示
    # ------------------------------------------------------------------
    def _clock_text(self, player):
        name = side_name(player)
        if self.replay_mode:
            return f"{name}  复盘模式（不计时）"

        board = self.board
        remain = board.remaining_seconds(player)
        used = board.used_seconds(player)
        move_remain = board.move_remaining(player)
        if math.isinf(move_remain):
            move_txt = "本步 不限"
        else:
            move_txt = f"本步 {max(0, int(math.ceil(move_remain)))}秒"

        active = (player == board.current_player and board.is_clock_running()
                  and board.timeout_info() is None)
        flag = "  ◀ 正在计时" if active else ""
        return (f"{name}  总剩余 {format_mmss(remain)}"
                f"（已用 {format_mmss(used)}）  {move_txt}{flag}")

    def _clock_label_style(self, player):
        if self.replay_mode:
            return "#DDDDDD", "#1F1F1F"
        board = self.board
        info = board.timeout_info()
        if info is not None and info[0] == player:
            return "#FFFFFF", "#B00020"          # 已超时：红底
        move_remain = board.move_remaining(player)
        if board.remaining_seconds(player) <= 60:
            return "#FFD54F", "#4A2A00"          # 读秒：黄字
        if not math.isinf(move_remain) and move_remain <= 10:
            return "#FFD54F", "#4A2A00"          # 本步读秒
        if player == board.current_player and board.is_clock_running():
            return "#FFFFFF", "#145A32"          # 行棋方：绿底
        return "#9E9E9E", "#1F1F1F"              # 等待方：灰字

    def _update_clock_labels(self):
        for player, var, label in (
            (Player.black, self.black_clock_var, self.lbl_black_clock),
            (Player.white, self.white_clock_var, self.lbl_white_clock),
        ):
            var.set(self._clock_text(player))
            fg, bg = self._clock_label_style(player)
            label.config(fg=fg, bg=bg)

    def start_clock(self):
        if self._clock_after_id is not None:
            self.root.after_cancel(self._clock_after_id)
        self._clock_after_id = self.root.after(CLOCK_TICK_MS, self._tick_clock)

    def _tick_clock(self):
        self._clock_after_id = None
        self._drain_ai_results()
        if self.replay_mode:
            return
        self._update_clock_labels()
        if self.board.is_game_over()[0]:
            self.check_game_over()
            return
        self._clock_after_id = self.root.after(CLOCK_TICK_MS, self._tick_clock)

    def _drain_ai_results(self):
        """把 AI 线程算好的走法搬到主线程执行（tkinter 只能在主线程操作）。"""
        while True:
            try:
                gen, move = self._ai_results.get_nowait()
            except queue.Empty:
                return
            self._apply_ai_move(move, gen)

    # ------------------------------------------------------------------
    #  走子
    # ------------------------------------------------------------------
    def on_canvas_click(self, event):
        if self.replay_mode or self.board.is_game_over()[0]:
            return
        row, col = self.get_row_col(event.x, event.y)
        clicked_point = Point(row, col)

        if clicked_point not in VALID_POINTS:
            return

        player = self.board.current_player
        if not self.config.is_human(player):
            return

        # 白方布置阶段：点击任意空交叉点放置预备白子
        if player == Player.white and self.board.white_reserve > 0:
            move = Move(place=clicked_point)
            if move in self.board.get_legal_moves(player):
                self._commit_move(move, player)
            return

        if self.selected_point is None:
            if self.board.get(clicked_point) == player:
                self.selected_point = clicked_point
                self.refresh()
        else:
            if clicked_point == self.selected_point:
                self.selected_point = None
                self.refresh()
            else:
                move = Move(self.selected_point, clicked_point)
                if move in self.board.get_legal_moves(player):
                    self.selected_point = None
                    self._commit_move(move, player)
                elif self.board.get(clicked_point) == player:
                    self.selected_point = clicked_point
                    self.refresh()

    def _commit_move(self, move, player):
        """落子、记录棋谱、刷新并让 AI 接着走。"""
        self._ai_generation += 1
        self.history.append(self.board.clone())
        self._record_move(move, player)
        self.board.do_move(move)
        self.refresh()
        self.check_game_over()
        self.maybe_ai_move()

    # ------------------------------------------------------------------
    #  终局
    # ------------------------------------------------------------------
    def check_game_over(self):
        if self.replay_mode:
            return
        is_over, winner = self.board.is_game_over()
        if not is_over:
            return

        info = self.board.timeout_info()
        self.board.stop_clock()
        self._update_clock_labels()

        self.game_record.set_result(
            result_for_winner(winner, self.board,
                              'timeout' if info is not None else None))
        self._refresh_move_list()

        if self._clock_after_id is not None:
            self.root.after_cancel(self._clock_after_id)
            self._clock_after_id = None
        self.stop_thinking()

        if self._game_result_shown:
            return
        self._game_result_shown = True

        winner_name = side_name(winner) if winner is not None else "无"
        if info is not None:
            loser_name = side_name(info[0])
            if info[1] == 'move':
                reason = f"{loser_name} 的单步限时已用尽，超时判负。"
            else:
                reason = f"{loser_name} 的总限时已用尽，超时判负。"
            messagebox.showinfo("游戏结束",
                                f"游戏结束！{reason}\n赢家是: {winner_name}")
        elif winner is None:
            messagebox.showinfo("游戏结束", "游戏结束！双方均未获胜，判为平局。")
        else:
            extra = ""
            if winner == Player.black and self.board.white_captured < 11:
                extra = "\n（连续 100 手黑方无吃子，白方未能困住黑方，判黑胜）"
            messagebox.showinfo("游戏结束", f"游戏结束！赢家是: {winner_name}{extra}")

    # ------------------------------------------------------------------
    #  重新开始 / 悔棋
    # ------------------------------------------------------------------
    def reset_game(self):
        self.stop_thinking()
        self.replay_record = None
        self.replay_index = -1
        self.board = self.make_board(self.config)   # 新棋盘 = 双方重新拥有自己的时限
        self.selected_point = None
        self.history.clear()
        self._game_result_shown = False
        self.game_record = SGFGame.new_game(self.config)
        self._refresh_move_list()
        self.board.restart_clock()
        self.refresh()
        self.start_clock()
        self.maybe_ai_move()

    def undo_move(self):
        """悔棋：回到人类上一步走棋之前的状态。

        history 记录的是"每一步走棋之前的局面"，一个完整回合由人类和 AI
        各一步构成，所以悔棋要连续回退，直到重新轮到人类玩家。
        人类对人类的棋局按一次悔棋撤销一手；AI 对 AI 的棋局也只是撤销一手。
        """
        if self.replay_mode:
            messagebox.showwarning("提示", "复盘模式下请先退出复盘！")
            return
        human_sides = [p for p in (Player.black, Player.white)
                       if self.config.is_human(p)]
        if human_sides and self.board.current_player not in human_sides:
            messagebox.showwarning("提示", "程序正在走子，请稍后再悔棋！")
            return
        if not self.history:
            messagebox.showwarning("提示", "没有可悔棋的步骤了！")
            return

        self.stop_thinking()

        while self.history:
            self.board = self.history.pop()
            if not human_sides:
                break
            if self.board.current_player in human_sides:
                break

        self.game_record.truncate_moves(len(self.history))
        self._refresh_move_list()
        self.selected_point = None
        # 悔棋后从当前时刻重新计时（不把刚才的思考/AI 耗时算进去）
        self.board.restart_clock()
        self._game_result_shown = False
        self._update_clock_labels()
        if not self.board.is_game_over()[0]:
            self.start_clock()
        self.refresh()
        self.maybe_ai_move()

    # ------------------------------------------------------------------
    #  AI 走子
    # ------------------------------------------------------------------
    def stop_thinking(self):
        """取消尚未执行的 AI 走子，并让在途的搜索结果失效。"""
        self._ai_generation += 1
        if self._ai_after_id is not None:
            try:
                self.root.after_cancel(self._ai_after_id)
            except tk.TclError:
                pass
            self._ai_after_id = None

    def maybe_ai_move(self):
        self.stop_thinking()
        if self.replay_mode or self.board.is_game_over()[0]:
            return
        if self.config.is_human(self.board.current_player):
            return
        self._ai_after_id = self.root.after(200, self.ai_move)

    def _ai_time_budget(self, player):
        level = self.config.agent_level(player) or 'beginner'
        budget = AI_BASE_TIME.get(level, 1.0)
        move_remain = self.board.move_remaining(player)
        if not math.isinf(move_remain):
            budget = min(budget, max(0.1, move_remain - 0.5))
        total_remain = self.board.remaining_seconds(player)
        budget = min(budget, max(0.1, total_remain - 0.5))
        return budget

    def ai_move(self):
        self._ai_after_id = None
        if self.replay_mode or self.board.is_game_over()[0]:
            return
        player = self.board.current_player
        if self.config.is_human(player):
            return

        level = self.config.agent_level(player) or 'beginner'
        budget = self._ai_time_budget(player)
        board_ref = self.board
        model_path = self.config.cnn_model_path

        self._ai_generation += 1
        gen = self._ai_generation

        def worker():
            try:
                move = select_move(board_ref, player, level, budget,
                                   model_path=model_path)
            except Exception as exc:
                print(f"[AI] {level} 走子失败：{exc}", flush=True)
                move = None
            # 结果放进队列，由主线程的计时循环取出执行
            self._ai_results.put((gen, move))

        threading.Thread(target=worker, daemon=True).start()

    def _apply_ai_move(self, move, gen):
        if gen != self._ai_generation:
            return
        if self.replay_mode or self.board.is_game_over()[0]:
            return
        if self.config.is_human(self.board.current_player):
            return
        if move is None:
            # AI 意外没给出走法时，绝不卡死：能走就随便走一步，走不了就判终局
            legal = self.board.get_legal_moves(self.board.current_player)
            if not legal:
                self.check_game_over()
                return
            move = legal[0]

        self.history.append(self.board.clone())
        self._record_move(move, self.board.current_player)
        self.board.do_move(move)
        self.selected_point = None
        self.refresh()
        self.check_game_over()
        # 人类对 AI 时这里会直接返回；AI 对 AI 时让另一方继续走
        self.maybe_ai_move()

    # ------------------------------------------------------------------
    #  棋谱记录 / SGF 导入导出 / 复盘
    # ------------------------------------------------------------------
    @property
    def replay_mode(self):
        return self.replay_record is not None

    def current_record(self):
        return self.replay_record if self.replay_mode else self.game_record

    def _record_move(self, move, player):
        self.game_record.add_move(player, move)
        self._refresh_move_list()

    def _refresh_move_list(self):
        record = self.current_record()
        self.move_listbox.delete(0, tk.END)
        if record is not None:
            for i in range(len(record.moves)):
                self.move_listbox.insert(tk.END, f"{i + 1:>2}. {record.notation(i)}")
        if self.replay_mode and self.replay_index >= 0:
            self.move_listbox.selection_set(self.replay_index)
            self.move_listbox.see(self.replay_index)
        self._update_replay_controls()

    def _update_replay_controls(self):
        if not self.replay_mode:
            prev_state = next_state = exit_state = tk.DISABLED
        else:
            total = len(self.replay_record.moves)
            prev_state = tk.NORMAL if self.replay_index >= 0 else tk.DISABLED
            next_state = tk.NORMAL if self.replay_index < total - 1 else tk.DISABLED
            exit_state = tk.NORMAL
        self.btn_prev.config(state=prev_state)
        self.btn_next.config(state=next_state)
        self.btn_exit_replay.config(state=exit_state)

    @staticmethod
    def next_record_name():
        """按 cleanqipu 里已有的 NNN.sgf 自动算下一个编号。"""
        used = []
        try:
            for name in os.listdir(RECORD_DIR):
                if name.lower().endswith('.sgf') and name[:3].isdigit():
                    used.append(int(name[:3]))
        except OSError:
            pass
        return f'{(max(used) + 1) if used else 1:03d}.sgf'

    def save_sgf(self):
        """把当前棋谱（含双方玩家、难度、时限等对局信息）保存到 cleanqipu。"""
        try:
            os.makedirs(RECORD_DIR, exist_ok=True)
        except OSError as exc:
            messagebox.showerror("保存失败", f"无法创建目录：\n{RECORD_DIR}\n{exc}")
            return
        path = filedialog.asksaveasfilename(
            title="保存 SGF 棋谱（默认存入 cleanqipu）",
            defaultextension=".sgf",
            initialdir=RECORD_DIR,
            initialfile=self.next_record_name(),
            filetypes=[("SGF 棋谱", "*.sgf"), ("文本文件", "*.txt"),
                       ("所有文件", "*.*")])
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.current_record().to_sgf())
            messagebox.showinfo("保存成功", f"棋谱已保存到:\n{path}")
        except OSError as exc:
            messagebox.showerror("保存失败", str(exc))

    def show_sgf(self):
        """在新窗口显示完整 SGF 文本，可一键复制。"""
        text = self.current_record().to_sgf()
        window = tk.Toplevel(self.root)
        window.title("SGF 棋谱")
        window.geometry("680x520")
        tk.Label(window, text="SGF 格式棋谱（根属性含对局设置：玩家、难度、时限）",
                 font=("Microsoft YaHei", 11, "bold")).pack(anchor=tk.W, padx=8, pady=6)
        box = tk.Text(window, wrap=tk.WORD, font=("Consolas", 11))
        box.pack(fill=tk.BOTH, expand=True, padx=8)
        box.insert("1.0", text)
        box.config(state=tk.DISABLED)

        def copy_text():
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            messagebox.showinfo("已复制", "SGF 棋谱已复制到剪贴板。")

        button_bar = tk.Frame(window)
        button_bar.pack(fill=tk.X, pady=8)
        tk.Button(button_bar, text="复制棋谱", font=("Arial", 11),
                  command=copy_text).pack(side=tk.LEFT, padx=12)
        tk.Button(button_bar, text="关闭", font=("Arial", 11),
                  command=window.destroy).pack(side=tk.RIGHT, padx=12)

    def load_sgf(self):
        """加载 .sgf 棋谱并进入复盘模式（按棋谱里的对局设置还原初始局面）。"""
        path = filedialog.askopenfilename(
            title="加载 SGF 棋谱",
            filetypes=[("SGF 棋谱", "*.sgf"), ("文本文件", "*.txt"),
                       ("所有文件", "*.*")])
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as f:
                record = SGFGame.from_sgf(f.read())
            if not record.moves:
                raise ValueError("棋谱中没有走法记录")
        except (OSError, ValueError, IndexError) as exc:
            messagebox.showerror("加载失败", str(exc))
            return
        self._start_replay(record)

    def _start_replay(self, record):
        self.stop_thinking()
        if self._clock_after_id is not None:
            self.root.after_cancel(self._clock_after_id)
            self._clock_after_id = None

        self.replay_record = record
        self.replay_index = -1
        self.selected_point = None
        self.history.clear()
        try:
            self._rebuild_replay_board()
        except (ValueError, IndexError) as exc:
            self.replay_record = None
            messagebox.showerror("棋谱无法复盘", str(exc))
            self.reset_game()
            return
        self._refresh_move_list()
        self.refresh()

    def _rebuild_replay_board(self):
        board = self.make_board(self.replay_record.match_config())
        for i in range(self.replay_index + 1):
            _, move, _ = self.replay_record.moves[i]
            if move not in board.get_legal_moves(board.current_player):
                raise ValueError(f"第 {i + 1} 步不是合法走法: "
                                 f"{self.replay_record.notation(i)}")
            board.do_move(move)
        board.stop_clock()
        self.board = board

    def replay_prev(self):
        if not self.replay_mode or self.replay_index < 0:
            return
        self.replay_index -= 1
        self._rebuild_replay_board()
        self._refresh_move_list()
        self.refresh()

    def replay_next(self):
        if not self.replay_mode:
            return
        if self.replay_index >= len(self.replay_record.moves) - 1:
            return
        self.replay_index += 1
        self._rebuild_replay_board()
        self._refresh_move_list()
        self.refresh()

    def exit_replay(self):
        self.reset_game()

    # ------------------------------------------------------------------
    def back_to_menu(self):
        """返回主菜单；对局未结束时先确认。"""
        finished = self.board.is_game_over()[0]
        if not finished and self.game_record.moves and not self.replay_mode:
            if not messagebox.askyesno("返回主菜单",
                                       "本局还没有结束，确定要返回主菜单吗？\n"
                                       "（未保存的棋谱会丢失）"):
                return
        self.app.show_menu()

    def stop(self):
        """离开本界面时停掉所有定时器与 AI 线程回调。"""
        self.stop_thinking()
        if self._clock_after_id is not None:
            try:
                self.root.after_cancel(self._clock_after_id)
            except tk.TclError:
                pass
            self._clock_after_id = None


# ======================================================================
#  窗口与界面切换
# ======================================================================
class KingdomApp:
    """管理根窗口与三个界面（主菜单 / 设置 / 棋盘）的切换。"""

    def __init__(self, root):
        self.root = root
        self.root.title("Kingdom - 国王与大臣棋")
        self.root.configure(bg="#F0F0F0")
        self.root.geometry("1060x800")
        self.root.minsize(960, 720)

        self.container = tk.Frame(root, bg="#F0F0F0")
        self.container.pack(fill=tk.BOTH, expand=True)
        self.current = None
        # 记住上一次的对局设置，方便连续对局
        self.last_config = None
        self.show_menu()

    # ------------------------------------------------------------------
    def _switch(self, screen):
        if self.current is not None:
            if hasattr(self.current, 'stop'):
                self.current.stop()
            self.current.destroy()
        self.current = screen
        screen.pack(fill=tk.BOTH, expand=True)

    def show_menu(self):
        self._switch(MenuScreen(self.container, self))

    def show_setup(self):
        self._switch(SetupScreen(self.container, self, self.last_config))

    def start_game(self, config):
        self.last_config = config
        self._switch(GameScreen(self.container, self, config))

    def quit_app(self):
        if self.current is not None and isinstance(self.current, GameScreen):
            self.current.stop()
        self.root.destroy()


def main():
    root = tk.Tk()
    KingdomApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()

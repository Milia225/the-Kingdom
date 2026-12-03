# gui.py
import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from gotypes import Player, Point, Move
from goboard_slow import Board, VALID_POINTS, PLAYER_TIME_LIMIT
from agent import select_move
from sgf import SGFGame, result_for_winner

# 棋谱统一保存目录：工程根目录下的 cleanqipu
RECORD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cleanqipu')


class KingdomGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Kingdom - 国王与大臣棋")
        self.root.resizable(False, False)

        # ================= 顶部按钮区域 =================
        button_frame = tk.Frame(root, bg="#F0F0F0")
        button_frame.pack(fill=tk.X, pady=5)

        self.btn_restart = tk.Button(button_frame, text="重新开始",
                                     font=("Arial", 12), command=self.reset_game)
        self.btn_restart.pack(side=tk.LEFT, padx=8)

        self.btn_undo = tk.Button(button_frame, text="悔棋",
                                  font=("Arial", 12), command=self.undo_move)
        self.btn_undo.pack(side=tk.LEFT, padx=8)

        tk.Label(button_frame, text="AI 难度:", font=("Arial", 12),
                 bg="#F0F0F0").pack(side=tk.LEFT, padx=(8, 5))
        self.difficulty_var = tk.StringVar(value="MCTS")
        self.difficulty_combo = ttk.Combobox(
            button_frame, textvariable=self.difficulty_var,
            values=["初级", "高级", "MCTS"], state="readonly", width=8
        )
        self.difficulty_combo.pack(side=tk.LEFT, padx=(0, 8))

        tk.Button(button_frame, text="保存棋谱", font=("Arial", 12),
                  command=self.save_sgf).pack(side=tk.LEFT, padx=5)
        tk.Button(button_frame, text="查看棋谱", font=("Arial", 12),
                  command=self.show_sgf).pack(side=tk.LEFT, padx=5)
        tk.Button(button_frame, text="加载棋谱", font=("Arial", 12),
                  command=self.load_sgf).pack(side=tk.LEFT, padx=5)
        # =======================================================

        # ================= 黑白双方计时条 =================
        clock_frame = tk.Frame(root, bg="#1F1F1F")
        clock_frame.pack(fill=tk.X, padx=8, pady=(0, 4))

        self.black_clock_var = tk.StringVar(value="黑方(国王)  剩余 40:00")
        self.white_clock_var = tk.StringVar(value="白方(大臣)  剩余 40:00")

        self.lbl_black_clock = tk.Label(
            clock_frame, textvariable=self.black_clock_var,
            font=("Microsoft YaHei", 11, "bold"), fg="#FFFFFF", bg="#1F1F1F",
            anchor=tk.W, padx=8, pady=4)
        self.lbl_black_clock.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.lbl_white_clock = tk.Label(
            clock_frame, textvariable=self.white_clock_var,
            font=("Microsoft YaHei", 11, "bold"), fg="#FFFFFF", bg="#1F1F1F",
            anchor=tk.E, padx=8, pady=4)
        self.lbl_white_clock.pack(side=tk.RIGHT, fill=tk.X, expand=True)
        # =======================================================

        self.CANVAS_WIDTH = 450
        self.CANVAS_HEIGHT = 720
        self.BG_COLOR = "#CFA065"
        self.BORDER_COLOR = "#5A3A22"
        self.LINE_COLOR = "black"

        body = tk.Frame(root)
        body.pack()
        self.canvas = tk.Canvas(body, width=self.CANVAS_WIDTH,
                                height=self.CANVAS_HEIGHT, bg=self.BG_COLOR)
        self.canvas.pack(side=tk.LEFT)

        # ================= 右侧棋谱面板 =================
        panel = tk.Frame(body, width=250, height=self.CANVAS_HEIGHT)
        panel.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))
        panel.pack_propagate(False)
        tk.Label(panel, text="棋谱（SGF 记法）",
                 font=("Arial", 13, "bold")).pack(anchor=tk.W, pady=(5, 3))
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
        # =======================================================

        # 网格参数
        self.STEP = 60
        self.CENTER_X = self.CANVAS_WIDTH // 2
        self.CENTER_Y = self.CANVAS_HEIGHT // 2
        self.START_Y = self.CENTER_Y - 4 * self.STEP
        self.RADIUS = 15

        # 核心状态
        self.board = Board()
        self.selected_point = None
        self.history = []
        self._ai_after_id = None
        self._ai_generation = 0
        self._clock_after_id = None
        self._game_result_shown = False

        # 棋谱（SGF）与复盘状态
        self.game_record = None
        self.replay_record = None
        self.replay_index = -1

        # 选择执子方
        self.human_player = self.ask_side()
        # 等待用户选择阵营的这段时间不应该计入任何一方的走子时间
        self.board.restart_clock()
        self.game_record = SGFGame.new_game(self.human_player, self.difficulty_var.get())

        # 绑定鼠标左键点击事件
        self.canvas.bind("<Button-1>", self.on_canvas_click)

        # 首次渲染
        self._refresh_move_list()
        self.refresh()
        self.start_clock()
        self.maybe_ai_move()

    def ask_side(self):
        answer = messagebox.askyesno(
            "选择阵营",
            "请选择你的阵营：\n\n是 —— 执黑方（国王），先行\n否 —— 执白方（大臣），后行"
        )
        return Player.black if answer else Player.white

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

        self.canvas.create_rectangle(25, 30, self.CANVAS_WIDTH - 25, self.CANVAS_HEIGHT - 30,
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
            if self.board.current_player == Player.black:
                turn_text = "黑方(国王) 行棋"
            elif self.board.white_reserve > 0:
                turn_text = "白方(大臣) 布置阶段"
            else:
                turn_text = "白方(大臣) 行棋"
            # 无论谁在走棋，都同时显示已吃白子数与预备白子数
            info_text = (f"已吃白子: {self.board.white_captured} / 11"
                         f"    预备白子: {self.board.white_reserve} / 16")
        self.canvas.create_text(self.CENTER_X, 52, text=turn_text,
                                font=("Microsoft YaHei", 15, "bold"),
                                fill=self.BORDER_COLOR)
        if info_text:
            self.canvas.create_text(self.CENTER_X, 76, text=info_text,
                                    font=("Microsoft YaHei", 12),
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
                        x - self.RADIUS, y - self.RADIUS, x + self.RADIUS, y + self.RADIUS,
                        fill=color, outline=outline, width=outline_width, tags="piece"
                    )

    def refresh(self):
        self.draw_board_lines()
        self.draw_pieces()
        self._update_clock_labels()
        self.root.update_idletasks()
        self.root.update()

    # ================= 走子时间显示（黑白分开计时） =================
    @staticmethod
    def _mmss(seconds):
        seconds = max(0, int(seconds))
        m, s = divmod(seconds, 60)
        return f"{m:02d}:{s:02d}"

    def _clock_text(self, player):
        """某一方的计时文字：剩余时间 + 已用时间 + 是否正在计时。"""
        name = "黑方(国王)" if player == Player.black else "白方(大臣)"
        if self.replay_mode:
            return f"{name}  复盘模式（不计时）"

        remain = self.board.remaining_seconds(player)
        remain_i = min(PLAYER_TIME_LIMIT, max(0, int(remain + 0.5)))
        used_i = PLAYER_TIME_LIMIT - remain_i
        active = (player == self.board.current_player
                  and self.board.is_clock_running()
                  and not self.board.is_game_over()[0])
        flag = "  ◀ 正在计时" if active else ""
        return f"{name}  剩余 {self._mmss(remain_i)}  已用 {self._mmss(used_i)}{flag}"

    def _clock_label_style(self, player):
        """根据计时状态返回标签的前景/背景色。"""
        if self.replay_mode:
            return "#DDDDDD", "#1F1F1F"
        remain = self.board.remaining_seconds(player)
        if remain <= 0:
            return "#FFFFFF", "#B00020"          # 已超时：红底
        if remain <= 60:
            return "#FFD54F", "#4A2A00"          # 读秒：黄字
        if player == self.board.current_player and self.board.is_clock_running():
            return "#FFFFFF", "#145A32"          # 行棋方：绿底
        return "#9E9E9E", "#1F1F1F"              # 等待方：灰字

    def _update_clock_labels(self):
        for player, var, lbl in (
            (Player.black, self.black_clock_var, self.lbl_black_clock),
            (Player.white, self.white_clock_var, self.lbl_white_clock),
        ):
            var.set(self._clock_text(player))
            fg, bg = self._clock_label_style(player)
            lbl.config(fg=fg, bg=bg)

    def start_clock(self):
        if self._clock_after_id is not None:
            self.root.after_cancel(self._clock_after_id)
        self._clock_after_id = self.root.after(1000, self._tick_clock)

    def _tick_clock(self):
        self._clock_after_id = None
        if self.replay_mode:
            return
        is_over, _winner = self.board.is_game_over()
        if is_over:
            self.refresh()
            self.check_game_over()
            return
        self.refresh()
        self.start_clock()

    def on_canvas_click(self, event):
        if self.replay_mode or self.board.is_game_over()[0]:
            return
        row, col = self.get_row_col(event.x, event.y)
        clicked_point = Point(row, col)

        if clicked_point not in VALID_POINTS:
            return

        player = self.board.current_player

        if player != self.human_player:
            return

        # 白方布置阶段：点击任意空交叉点放置预备白子
        if player == Player.white and self.board.white_reserve > 0:
            move = Move(place=clicked_point)
            if move in self.board.get_legal_moves(player):
                self._ai_generation += 1
                self.history.append(self.board.clone())
                self._record_move(move, player)
                self.board.do_move(move)
                self.refresh()
                self.check_game_over()
                self.maybe_ai_move()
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
                legal_moves = self.board.get_legal_moves(player)

                if move in legal_moves:
                    self._ai_generation += 1
                    self.history.append(self.board.clone())
                    self._record_move(move, player)

                    self.board.do_move(move)
                    self.selected_point = None
                    self.refresh()
                    self.check_game_over()
                    self.maybe_ai_move()
                else:
                    if self.board.get(clicked_point) == player:
                        self.selected_point = clicked_point
                        self.refresh()

    def check_game_over(self):
        if self.replay_mode:
            return
        is_over, winner = self.board.is_game_over()
        if not is_over:
            return
        # 先把超时方找出来，再停表（停表会把最后一段时间结算进去）
        timed_out = self.board.timeout_loser()
        self.board.stop_clock()
        self._update_clock_labels()

        self.game_record.set_result(
            result_for_winner(winner, self.board,
                              'timeout' if timed_out is not None else None))
        self._refresh_move_list()

        if self._clock_after_id is not None:
            self.root.after_cancel(self._clock_after_id)
            self._clock_after_id = None

        if self._game_result_shown:
            return
        self._game_result_shown = True

        winner_name = "黑方(国王)" if winner == Player.black else "白方(大臣)"
        if timed_out is not None:
            loser_name = "黑方(国王)" if timed_out == Player.black else "白方(大臣)"
            messagebox.showinfo(
                "游戏结束",
                f"游戏结束！{loser_name} 的 40 分钟走子时间已用尽，超时判负。\n"
                f"赢家是: {winner_name}")
        elif winner is None:
            messagebox.showinfo("游戏结束", "游戏结束！双方均未获胜，判为平局。")
        else:
            messagebox.showinfo("游戏结束", f"游戏结束！赢家是: {winner_name}" + ("" if winner == Player.white or self.board.white_captured >= 11 else "\n（连续100手黑方无吃子，白方未能困住黑方，判黑胜）"))

    def reset_game(self):
        self._ai_generation += 1
        self.replay_record = None
        self.replay_index = -1
        self.board = Board()   # 新棋盘 = 黑白双方各重新获得 40 分钟
        self.selected_point = None
        self.history.clear()
        self._game_result_shown = False
        self.game_record = SGFGame.new_game(self.human_player, self.difficulty_var.get())
        self._refresh_move_list()
        self.refresh()
        self.start_clock()
        self.maybe_ai_move()

    # ============ 悔棋：修复为回到"人类上一步走棋之前"的状态 ============
    def undo_move(self):
        """悔棋：撤销到人类上一步走棋之前的状态。

        history 记录的是"每一步走棋之前的局面"。而"完整一轮"由人类 + AI
        各走一步构成，所以按一次悔棋要连续回退（先撤回 AI 那步，再撤回
        人类自己那步），直到恢复后的 current_player 重新变成人类玩家。
        """
        if self.replay_mode:
            messagebox.showwarning("提示", "复盘模式下请先退出复盘！")
            return
        if self.board.current_player != self.human_player:
            messagebox.showwarning("提示", "程序正在走子，请稍后再悔棋！")
            return
        if not self.history:
            messagebox.showwarning("提示", "没有可悔棋的步骤了！")
            return

        self._ai_generation += 1  # 使在途 AI 结果失效

        while self.history:
            self.board = self.history.pop()
            if self.board.current_player == self.human_player:
                break
            # 否则继续回退（说明刚才弹掉的是 AI 那一步，还得再撤人类那步）

        self.game_record.truncate_moves(len(self.history))
        self._refresh_move_list()
        self.selected_point = None
        # 悔棋后从当前时刻重新开始为行棋方计时（不把思考/AI 耗时算进去）
        self.board.restart_clock()
        self._game_result_shown = False
        if not self.board.is_game_over()[0]:
            self.start_clock()   # 若刚才因终局停了表，重新启动走时
        self.refresh()
        # 若回退到最初局面且 AI 是先手（例如人执白），让 AI 重新走一步
        self.maybe_ai_move()

    # ================= 人机对弈：机器决策 =================
    def maybe_ai_move(self):
        if self._ai_after_id is not None:
            self.root.after_cancel(self._ai_after_id)
            self._ai_after_id = None

        if self.replay_mode:
            return
        if self.board.is_game_over()[0]:
            return
        if self.board.current_player == self.human_player:
            return

        self._ai_after_id = self.root.after(300, self.ai_move)

    def ai_move(self):
        self._ai_after_id = None

        if self.replay_mode:
            return
        if self.board.is_game_over()[0]:
            return
        if self.board.current_player == self.human_player:
            return

        level = {"初级": "beginner", "高级": "advanced", "MCTS": "mcts"}.get(
            self.difficulty_var.get(), "mcts")
        player = self.board.current_player
        board_ref = self.board

        self._ai_generation += 1
        gen = self._ai_generation

        def worker():
            try:
                move = select_move(board_ref, player, level)
            except Exception:
                move = None
            self.root.after(0, lambda: self._apply_ai_move(move, gen))

        threading.Thread(target=worker, daemon=True).start()

    def _apply_ai_move(self, move, gen):
        if gen != self._ai_generation:
            return
        if move is None:
            return
        if self.replay_mode:
            return
        if self.board.is_game_over()[0]:
            return
        if self.board.current_player == self.human_player:
            return

        self.history.append(self.board.clone())
        self._record_move(move, self.board.current_player)
        self.board.do_move(move)
        self.selected_point = None
        self.refresh()
        self.check_game_over()

    # ================= 棋谱记录 / SGF 导入导出 / 复盘 =================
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
        """把当前棋谱保存到 cleanqipu 目录（默认按编号命名）。"""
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
        window.geometry("640x480")
        tk.Label(window, text="SGF 格式棋谱（兼容围棋 SGF 语法）",
                 font=("Arial", 12, "bold")).pack(anchor=tk.W, padx=8, pady=6)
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
        """加载 .sgf 棋谱并进入复盘模式。"""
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
        self._ai_generation += 1
        if self._ai_after_id is not None:
            self.root.after_cancel(self._ai_after_id)
            self._ai_after_id = None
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
            self.board = Board()
            messagebox.showerror("棋谱无法复盘", str(exc))
            return
        self._refresh_move_list()
        self.refresh()

    def _rebuild_replay_board(self):
        board = Board()
        for i in range(self.replay_index + 1):
            _, move, _ = self.replay_record.moves[i]
            if move not in board.get_legal_moves(board.current_player):
                raise ValueError(f"第 {i + 1} 步不是合法走法: "
                                 f"{self.replay_record.notation(i)}")
            board.do_move(move)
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


if __name__ == "__main__":
    root = tk.Tk()
    app = KingdomGUI(root)
    root.mainloop()
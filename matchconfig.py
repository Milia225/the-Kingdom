# matchconfig.py
"""对局配置：一局棋双方分别是谁、AI 难度与时限。

这份配置决定了三件事：

1. 计时规则：双方各自的总限时（默认 40 分钟）与单步限时（默认 60 秒）；
2. 每一方由谁来操作：人类 / 深度搜索 AI（初级、高级）/ 蒙特卡洛 AI / CNN AI
   （初级、高级、专家，三档共用同一份权重，难度体现在搜索力度）；
3. 初始局面固定（黑方 2 颗国王、白方 23 颗大臣），不再支持让子/让步。

对局开始时会把整份配置写入 SGF 棋谱的根属性，因此复盘时能据此还原
初始局面与对局信息。
"""

from dataclasses import dataclass, field, replace

from gotypes import Player
from goboard_slow import (PLAYER_TIME_LIMIT, MOVE_TIME_LIMIT,
                          DEFAULT_REPEAT_LIMIT, MAX_REPEAT_LIMIT)

# ===== 玩家类型（AI 大类）=====
HUMAN = "人类"
DEEP_SEARCH = "深度搜索AI"      # 含"初级""高级"两个细分难度
MCTS = "蒙特卡洛AI"             # 没有细分难度
CNN = "CNN AI"                  # 含"初级""高级""专家"三个搜索力度

PLAYER_TYPES = (HUMAN, DEEP_SEARCH, MCTS, CNN)

# 每个 AI 大类下可选的难度；空元组表示该大类没有细分难度
DIFFICULTIES = {
    HUMAN: (),
    DEEP_SEARCH: ("初级", "高级"),
    MCTS: (),
    CNN: ("初级", "高级", "专家"),
}

# 难度 -> agent.select_move 使用的等级代号（深度搜索用）
DIFFICULTY_CODES = {"初级": "beginner", "高级": "advanced"}
MCTS_CODE = "mcts"
# CNN 三档难度单独映射，避免与深度搜索的同名难度混淆
CNN_DIFFICULTY_CODES = {
    "初级": "cnn_basic",
    "高级": "cnn_advanced",
    "专家": "cnn_master",
}

# ===== 默认值 =====
DEFAULT_TOTAL_MINUTES = PLAYER_TIME_LIMIT // 60      # 40 分钟
DEFAULT_MOVE_SECONDS = int(MOVE_TIME_LIMIT)          # 60 秒
DEFAULT_DIFFICULTY = "高级"
MAX_TOTAL_MINUTES = 600
MAX_MOVE_SECONDS = 3600


def parse_int(text, name, low, high):
    """把输入框里的文字转成区间内的整数，失败时抛出带中文说明的 ValueError。"""
    try:
        value = int(str(text).strip())
    except (TypeError, ValueError):
        raise ValueError(f"{name} 必须填数字。")
    if value < low or value > high:
        raise ValueError(f"{name} 必须在 {low} ~ {high} 之间。")
    return value


@dataclass
class SideConfig:
    """棋盘上某一方（黑方或白方）的对局设置。"""

    player_type: str = HUMAN
    difficulty: str = ""
    total_minutes: int = DEFAULT_TOTAL_MINUTES
    move_seconds: int = DEFAULT_MOVE_SECONDS

    # ---------- 基本判断 ----------
    def is_human(self) -> bool:
        return self.player_type == HUMAN

    def is_ai(self) -> bool:
        return not self.is_human()

    @property
    def total_seconds(self) -> int:
        return int(self.total_minutes) * 60

    def agent_level(self):
        """返回给 agent.select_move 的等级代号；人类返回 None。"""
        if self.is_human():
            return None
        if self.player_type == MCTS:
            return MCTS_CODE
        if self.player_type == CNN:
            return CNN_DIFFICULTY_CODES.get(self.difficulty, "cnn_advanced")
        return DIFFICULTY_CODES.get(self.difficulty, "advanced")

    # ---------- 显示 ----------
    def label(self) -> str:
        """如：人类 / 深度搜索AI(高级) / 蒙特卡洛AI / CNN AI(专家)。"""
        if self.is_human():
            return HUMAN
        if self.difficulty:
            return f"{self.player_type}({self.difficulty})"
        return self.player_type

    def summary(self) -> str:
        move_txt = f"{self.move_seconds} 秒" if self.move_seconds else "不限"
        return (f"{self.label()}｜总限时 {self.total_minutes} 分"
                f"｜单步 {move_txt}")

    def copy(self) -> "SideConfig":
        return replace(self)


@dataclass
class MatchConfig:
    """一局棋的完整对局配置。"""

    white: SideConfig = field(default_factory=SideConfig)
    black: SideConfig = field(default_factory=SideConfig)
    # 同一局面出现到第 N 次判和；0 = 不判和（只靠 100 手无吃子规则结束）
    repeat_limit: int = DEFAULT_REPEAT_LIMIT
    # CNN AI 共用的权重文件；留空表示用 cnn.ai 的默认查找顺序
    cnn_model_path: str = ""

    # ---------- 取用 ----------
    def side(self, player: Player) -> SideConfig:
        return self.black if player == Player.black else self.white

    def is_human(self, player: Player) -> bool:
        return self.side(player).is_human()

    def agent_level(self, player: Player):
        return self.side(player).agent_level()

    @property
    def both_human(self) -> bool:
        return self.black.is_human() and self.white.is_human()

    @property
    def both_ai(self) -> bool:
        return self.black.is_ai() and self.white.is_ai()

    @property
    def has_human(self) -> bool:
        return not self.both_ai

    @property
    def uses_cnn(self) -> bool:
        return self.black.player_type == CNN or self.white.player_type == CNN

    # ---------- 棋盘 ----------
    def board_kwargs(self) -> dict:
        """构造初始棋盘（各方各自时限 + 重复判和规则）所需的参数。"""
        return dict(
            repeat_limit=self.repeat_limit,
            time_limits={Player.black: self.black.total_seconds,
                         Player.white: self.white.total_seconds},
            move_limits={Player.black: float(self.black.move_seconds),
                         Player.white: float(self.white.move_seconds)},
        )

    def summary_lines(self) -> tuple:
        """棋盘上方显示的两行对局信息。"""
        return (f"黑方(国王)：{self.black.summary()}",
                f"白方(大臣)：{self.white.summary()}")

    # ---------- SGF 存取 ----------
    def to_sgf_props(self) -> dict:
        """转换成 SGF 根属性，随棋谱一起保存。"""
        return {
            'PB': [self.black.label()],
            'PW': [self.white.label()],
            'BT': [str(self.black.total_seconds)],     # 黑方总限时（秒）
            'WT': [str(self.white.total_seconds)],     # 白方总限时（秒）
            'BM': [str(self.black.move_seconds)],      # 黑方单步限时（秒）
            'WM': [str(self.white.move_seconds)],     # 白方单步限时（秒）
            'RL': [str(self.repeat_limit)],           # 重复局面判和次数（0 = 不判）
        }

    @classmethod
    def from_sgf_props(cls, metadata: dict) -> "MatchConfig":
        """从棋谱根属性还原对局配置（缺省字段用默认值）。"""
        def _raw(key, default=''):
            values = metadata.get(key)
            if not values:
                return default
            return values[0]

        def _int(key, default, low, high):
            try:
                value = int(str(_raw(key, default)).strip())
            except (TypeError, ValueError):
                return default
            return max(low, min(high, value))

        config = cls()
        for player, prefix in ((Player.black, 'B'), (Player.white, 'W')):
            side = config.side(player)
            player_type, difficulty = parse_player_label(_raw('P' + prefix, ''))
            side.player_type = player_type
            side.difficulty = difficulty
            seconds = _int(prefix + 'T', DEFAULT_TOTAL_MINUTES * 60,
                           60, MAX_TOTAL_MINUTES * 60)
            side.total_minutes = max(1, seconds // 60)
            side.move_seconds = _int(prefix + 'M', DEFAULT_MOVE_SECONDS,
                                     0, MAX_MOVE_SECONDS)
        config.repeat_limit = _int('RL', DEFAULT_REPEAT_LIMIT, 0, MAX_REPEAT_LIMIT)
        return config

    @classmethod
    def legacy(cls, human_player: Player, level_name: str) -> "MatchConfig":
        """兼容旧接口：new_game(人类执子方, 难度名)。"""
        level_name = (level_name or '').strip()
        if level_name.upper() == 'MCTS' or level_name == '蒙特卡洛':
            ai_side = SideConfig(player_type=MCTS)
        elif level_name == '初级':
            ai_side = SideConfig(player_type=DEEP_SEARCH, difficulty='初级')
        else:
            ai_side = SideConfig(player_type=DEEP_SEARCH, difficulty='高级')
        config = cls()
        config.white = ai_side
        config.black = ai_side.copy()
        config.side(human_player).player_type = HUMAN
        config.side(human_player).difficulty = ""
        return config


def parse_player_label(label: str) -> tuple:
    """把 "深度搜索AI(高级)" 这样的文字解析成 (玩家类型, 难度)。"""
    text = (label or '').strip()
    if text.startswith(DEEP_SEARCH):
        difficulty = ""
        if '(' in text:
            difficulty = text.split('(', 1)[1].rstrip(')').strip()
        if difficulty not in DIFFICULTIES[DEEP_SEARCH]:
            difficulty = DEFAULT_DIFFICULTY
        return DEEP_SEARCH, difficulty
    if text.startswith(CNN):
        difficulty = ""
        if '(' in text:
            difficulty = text.split('(', 1)[1].rstrip(')').strip()
        if difficulty not in DIFFICULTIES[CNN]:
            difficulty = "高级"
        return CNN, difficulty
    if text.startswith(MCTS):
        return MCTS, ""
    return HUMAN, ""


def default_match_config() -> MatchConfig:
    """默认开局：白方人类、黑方深度搜索 AI（高级），40 分钟 / 60 秒。"""
    return MatchConfig(
        white=SideConfig(player_type=HUMAN),
        black=SideConfig(player_type=DEEP_SEARCH, difficulty=DEFAULT_DIFFICULTY),
    )

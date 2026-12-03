# sgf.py
"""SGF 风格棋谱：记录、保存、解析与复盘。

借鉴围棋的 SGF（Smart Game Format）文本语法：

    (;AP[the-Kingdom:1.0]CA[UTF-8]SZ[5:9]DT[2026-11-18]PB[人类]PW[电脑(MCTS)]RE[?]
     ;B[cc][dc]
     ;W[aa]
     ;B[ce][ae])

坐标约定：SGF 以字母表示交叉点（先列后行）。本棋棋盘为 5 列 x 9 行，
列 a-e、行 a-i，例如 (row=2, col=2) -> "cc"。

走法编码：
    B[起点][终点]   黑方（国王）沿连线移动或跳吃
    W[起点][终点]   白方（大臣）布置完成后的移动
    W[落点]         白方布置阶段放置预备白子（仅一个坐标）

结果 RE：B+11（黑吃满 11 子）、B+Block / W+Block（困毙）、0（平局）、?（未结束）。
"""

import datetime

from gotypes import Player, Point, Move
from matchconfig import MatchConfig

_LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
_BOARD_ROWS = 9
_BOARD_COLS = 5


def point_to_sgf(point: Point) -> str:
    """把棋盘坐标转换为 SGF 字母坐标，如 Point(2, 2) -> 'cc'。"""
    return _LETTERS[point.col] + _LETTERS[point.row]


def sgf_to_point(text: str) -> Point:
    """把 SGF 字母坐标转换为 Point。"""
    text = text.strip()
    if len(text) != 2:
        raise ValueError(f"非法 SGF 坐标: {text!r}")
    col, row = _LETTERS.find(text[0]), _LETTERS.find(text[1])
    if not (0 <= col < _BOARD_COLS and 0 <= row < _BOARD_ROWS):
        raise ValueError(f"坐标超出棋盘范围: {text!r}")
    return Point(row, col)


def result_for_winner(winner, board, reason=None) -> str:
    """根据棋盘终局状态生成 SGF 的 RE 属性值。

    reason: None / 'timeout'。超时判负时按 SGF 惯例记为 B+T / W+T
    （T 表示 Time，即某一方因超时告负）。
    """
    if winner is None:
        return '0'
    side = 'B' if winner == Player.black else 'W'
    if reason == 'timeout':
        return side + '+T'
    if winner == Player.black:
        return 'B+11' if board.white_captured >= 11 else 'B+100'
    return 'W+Block'


def _escape(text) -> str:
    """转义 SGF 属性值中的特殊字符。"""
    out = []
    for ch in str(text):
        if ch == '\\':
            out.append('\\\\')
        elif ch == ']':
            out.append('\\]')
        elif ch == '\n':
            out.append('\\n')
        else:
            out.append(ch)
    return ''.join(out)


def _parse_nodes(text):
    """解析 SGF 文本为节点列表；每个节点是 属性 -> [值列表] 的字典。"""
    nodes = []
    i, n = 0, len(text)
    while i < n:
        if text[i] != ';':
            i += 1
            continue
        i += 1
        props = {}
        while i < n and text[i] != ';':
            if text[i].isspace():
                i += 1
                continue
            start = i
            while i < n and text[i].isalpha() and text[i].isupper():
                i += 1
            ident = text[start:i]
            if not ident:
                i += 1
                continue
            values = []
            while i < n and text[i] == '[':
                i += 1
                buf = []
                while i < n:
                    ch = text[i]
                    if ch == '\\':
                        i += 1
                        if i >= n:
                            break
                        esc = text[i]
                        if esc == 'n':
                            buf.append('\n')
                        elif esc == 't':
                            buf.append('\t')
                        elif esc == 'r':
                            buf.append('\r')
                        else:
                            buf.append(esc)
                        i += 1
                    elif ch == ']':
                        i += 1
                        break
                    else:
                        buf.append(ch)
                        i += 1
                values.append(''.join(buf))
            props[ident] = values
        if props:
            nodes.append(props)
    return nodes


class SGFGame:
    """一局棋的棋谱：根属性 + 有序走法列表。"""

    def __init__(self, metadata=None):
        self.metadata = {}
        for key, value in (metadata or {}).items():
            self.metadata[key] = list(value) if isinstance(value, (list, tuple)) else [str(value)]
        self.moves = []  # [(Player, Move, comment), ...]

    @classmethod
    def new_game(cls, config, level_name=None):
        """创建一局新棋谱，自动填入完整的对局信息。

        config: MatchConfig（双方的玩家类型、AI 难度、总限时、单步限时、让步/让子）。
        兼容旧接口：new_game(人类执子方, 难度名)。
        """
        if not isinstance(config, MatchConfig):
            config = MatchConfig.legacy(config, level_name)

        metadata = {
            'AP': ['the-Kingdom:1.0'],
            'CA': ['UTF-8'],
            'SZ': ['5:9'],
            'RU': ['国王与大臣棋'],
            'EV': ['国王与大臣棋对局'],
            'DT': [datetime.date.today().isoformat()],
            'RE': ['?'],
        }
        metadata.update(config.to_sgf_props())
        return cls(metadata)

    def match_config(self):
        """从棋谱根属性还原本局的对局配置。"""
        return MatchConfig.from_sgf_props(self.metadata)

    @property
    def result(self):
        return self.metadata.get('RE', ['?'])[0]

    def add_move(self, player, move, comment=None):
        self.moves.append((player, move, comment))

    def truncate_moves(self, count):
        """悔棋时删除第 count 步之后的记录。"""
        if count < len(self.moves):
            del self.moves[count:]

    def set_result(self, result):
        self.metadata['RE'] = [result]

    def notation(self, index):
        """返回第 index 步的 SGF 记法，如 B[cc][dc]。"""
        player, move, _ = self.moves[index]
        side = 'B' if player == Player.black else 'W'
        if move.is_placement:
            return f"{side}[{point_to_sgf(move.place)}]"
        return f"{side}[{point_to_sgf(move.start)}][{point_to_sgf(move.end)}]"

    def to_sgf(self):
        """序列化为 SGF 文本。"""
        root = ''.join(
            key + ''.join(f'[{_escape(v)}]' for v in values)
            for key, values in self.metadata.items()
        )
        lines = ['(', ';' + root]
        for i, (player, move, comment) in enumerate(self.moves):
            node = ';' + self.notation(i)
            if comment:
                node += f'C[{_escape(comment)}]'
            lines.append(node)
        lines.append(')')
        return '\n'.join(lines) + '\n'

    @classmethod
    def from_sgf(cls, text):
        """从 SGF 文本解析出棋谱（忽略未知属性与变体之外的节点）。"""
        nodes = _parse_nodes(text)
        if not nodes:
            raise ValueError("未找到任何 SGF 节点")
        metadata = {key: list(values) for key, values in nodes[0].items()}
        for key, default in (('AP', ['the-Kingdom:1.0']), ('CA', ['UTF-8']),
                             ('SZ', ['5:9']), ('RE', ['?'])):
            metadata.setdefault(key, default)
        game = cls(metadata)

        for node in nodes[1:]:
            if 'B' in node:
                player, values = Player.black, node['B']
            elif 'W' in node:
                player, values = Player.white, node['W']
            else:
                continue
            if len(values) == 1:
                move = Move(place=sgf_to_point(values[0]))
            elif len(values) == 2:
                move = Move(sgf_to_point(values[0]), sgf_to_point(values[1]))
            else:
                raise ValueError(f"非法走法属性: {values!r}")
            comment = node.get('C', [None])[0]
            game.add_move(player, move, comment)
        return game

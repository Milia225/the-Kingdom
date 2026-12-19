# cnn/dataset.py
"""从 SGF 棋谱构建 (局面, 走法) 监督学习样本。

流程
====
1. 读取 ``cleanqipu/*.sgf``；
2. **按完整着法序列去重**（54 个文件中有 5 组重复，去重后 49 局）；
3. 按当前 ``goboard_slow.Board`` 规则逐手重放，校验每一手合法；
4. 每一手之前记录特征张量 + 动作下标 + 合法动作掩码；
5. 按"局"划分训练集 / 验证集，避免同一局的相邻局面泄漏。
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import Dataset

from cnn.encoding import (
    MOVE_OFFSET, NUM_ACTIONS, NUM_PLANES, NUM_POINTS, POINT_INDEX,
    VALID_POINTS_SORTED, encode_board, encode_move, legal_mask,
)
from goboard_slow import Board
from gotypes import Point
from sgf import SGFGame

#: 固定验证集：编号 006 021 024 026 030 033 035 039 051 053 十局。
#: 这些棋谱只做验证，绝不进入训练集。
FIXED_VAL_FILES: tuple[str, ...] = (
    "006.sgf", "021.sgf", "024.sgf", "026.sgf", "030.sgf",
    "033.sgf", "035.sgf", "039.sgf", "051.sgf", "053.sgf",
)


@dataclass
class GameRecord:
    """一局去重后的棋谱。"""

    path: Path
    moves: list                       # [(Player, Move, comment), ...]
    result: str = "?"
    samples: int = 0
    illegal_ply: int | None = None    # 非法手所在手数（None 表示全部合法）


@dataclass
class DatasetStats:
    """构建数据集时的统计信息，用于报告与自检。"""

    files: int = 0
    duplicates: list = field(default_factory=list)
    games: int = 0
    extra_files: int = 0
    extra_games: int = 0
    skipped: list = field(default_factory=list)
    samples: int = 0
    train_samples: int = 0
    val_samples: int = 0
    train_samples_aug: int = 0
    augment_copies: int = 1
    train_games: int = 0
    val_games: int = 0
    val_files: list = field(default_factory=list)
    train_files: list = field(default_factory=list)
    mean_legal: float = 0.0
    class_counts: np.ndarray | None = None

    def as_dict(self) -> dict:
        return {
            "sgf_files": self.files,
            "duplicate_files": len(self.duplicates),
            "unique_games": self.games,
            "extra_sgf_files": self.extra_files,
            "extra_games": self.extra_games,
            "total_games": self.games + self.extra_games,
            "skipped_games": len(self.skipped),
            "samples": self.samples,
            "train_games": self.train_games,
            "val_games": self.val_games,
            "val_files": self.val_files,
            "train_files": self.train_files,
            "train_samples": self.train_samples,
            "train_samples_augmented": self.train_samples_aug,
            "augment_copies": self.augment_copies,
            "val_samples": self.val_samples,
            "mean_legal_moves": round(self.mean_legal, 3),
        }


def _game_key(game: SGFGame) -> tuple:
    """用完整着法序列作为一局棋的唯一指纹。"""
    return tuple((player, move) for player, move, _ in game.moves)


def load_games(qipu_dir: Path) -> tuple[list[GameRecord], DatasetStats]:
    """读取目录下全部 SGF，按着法序列去重。"""
    stats = DatasetStats()
    files = sorted(Path(qipu_dir).glob("*.sgf"))
    stats.files = len(files)

    seen: dict[tuple, str] = {}
    games: list[GameRecord] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        try:
            game = SGFGame.from_sgf(text)
        except Exception as exc:                      # 解析失败不静默吞掉
            stats.skipped.append((path.name, f"解析失败: {exc}"))
            continue
        key = _game_key(game)
        if key in seen:
            stats.duplicates.append((path.name, seen[key]))
            continue
        seen[key] = path.name
        games.append(GameRecord(path=path, moves=game.moves,
                                result=game.result))

    stats.games = len(games)
    return games, stats


def replay_game(game: GameRecord) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """重放一局，返回 ``(X, y, masks)``。

    * X: ``(n, NUM_PLANES, 9, 5)`` float32（当前 NUM_PLANES=6）
    * y: ``(n,)`` int64 动作下标
    * masks: ``(n, 1406)`` bool 合法动作掩码
    """
    board = Board()
    board.stop_clock()                    # 复盘不计时，避免 40 分钟判负

    xs: list[np.ndarray] = []
    ys: list[int] = []
    masks: list[np.ndarray] = []

    for ply, (player, move, _comment) in enumerate(game.moves, 1):
        if board.current_player is not player:
            raise ValueError(f"第 {ply} 手行棋方不符")
        legal = board.get_legal_moves(player)
        if move not in legal:
            raise ValueError(f"第 {ply} 手非法: {move!r}")
        xs.append(encode_board(board))
        ys.append(encode_move(move))
        masks.append(legal_mask(board, player, legal))
        board.do_move(move)

    if not xs:
        return (np.empty((0, NUM_PLANES, 9, 5), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
                np.empty((0, NUM_ACTIONS), dtype=bool))
    return np.stack(xs), np.asarray(ys, dtype=np.int64), np.stack(masks)


def build_arrays(games: list[GameRecord]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int], list]:
    """把多局棋谱拼成数组，并返回每局样本数与被跳过的对局。"""
    xs, ys, ms = [], [], []
    counts: list[int] = []
    bad: list = []
    for game in games:
        try:
            x, y, m = replay_game(game)
        except ValueError as exc:
            game.illegal_ply = -1
            bad.append((game.path.name, str(exc)))
            continue
        if len(y) == 0:
            bad.append((game.path.name, "空棋谱"))
            continue
        game.samples = len(y)
        xs.append(x)
        ys.append(y)
        ms.append(m)
        counts.append(len(y))
    if not xs:
        raise RuntimeError("没有任何可用棋谱")
    return (np.concatenate(xs), np.concatenate(ys),
            np.concatenate(ms), counts, bad)


def transform_point(point: Point, k: int) -> Point:
    """棋盘对称变换：0 恒等，1 左右镜像，2 上下镜像，3 旋转 180°。"""
    row, col = point
    if k == 1:
        col = 4 - col
    elif k == 2:
        row = 8 - row
    elif k == 3:
        row, col = 8 - row, 4 - col
    return Point(row, col)


def transform_action(index: int, k: int) -> int:
    """把动作下标按对称变换映射到新下标（放置与走子分别处理）。"""
    if k == 0:
        return index
    if index < NUM_POINTS:
        return POINT_INDEX[transform_point(VALID_POINTS_SORTED[index], k)]
    rest = index - MOVE_OFFSET
    start = VALID_POINTS_SORTED[rest // NUM_POINTS]
    end = VALID_POINTS_SORTED[rest % NUM_POINTS]
    return (MOVE_OFFSET
            + POINT_INDEX[transform_point(start, k)] * NUM_POINTS
            + POINT_INDEX[transform_point(end, k)])


def _augment_lut(k: int) -> np.ndarray:
    return np.asarray([transform_action(i, k) for i in range(NUM_ACTIONS)],
                      dtype=np.int64)


#: 3 种镜像对应的动作下标映射表（规则与连通关系在镜像下不变已单独校验）
_AUG_LUT = {k: _augment_lut(k) for k in (1, 2, 3)}
# 镜像/180° 旋转均为对合变换，因此下标映射的逆映射就是它本身；
# 掩码增强时直接用 masks[:, lut] 即可把合法标记搬到新下标上。
for _lut in _AUG_LUT.values():
    assert np.array_equal(_lut[_lut], np.arange(NUM_ACTIONS))


def mirror_planes(x: np.ndarray, k: int) -> np.ndarray:
    """对 ``(n, C, 9, 5)`` 特征张量做棋盘对称变换。"""
    if k == 0:
        return x
    if k == 1:
        return np.ascontiguousarray(np.flip(x, axis=3))
    if k == 2:
        return np.ascontiguousarray(np.flip(x, axis=2))
    return np.ascontiguousarray(np.flip(x, axis=(2, 3)))


def augment_arrays(x: np.ndarray, y: np.ndarray, copies: int = 4,
                   masks: np.ndarray | None = None):
    """把训练集扩充为恒等 + 左右 + 上下 + 180° 旋转共 ``copies`` 份。

    提供 ``masks`` 时，合法动作掩码按相同的下标映射一起变换并返回，
    保证增强后的样本仍然能在掩码上做交叉熵。
    """
    copies = max(1, min(copies, 4))
    if copies == 1:
        return (x, y) if masks is None else (x, y, masks)
    xs, ys = [x], [y]
    ms = [masks] if masks is not None else None
    for k in range(1, copies):
        xs.append(mirror_planes(x, k))
        ys.append(_AUG_LUT[k][y])
        if ms is not None:
            ms.append(masks[:, _AUG_LUT[k]])
    if ms is None:
        return np.concatenate(xs), np.concatenate(ys)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ms)


def split_games_by_files(games: list[GameRecord],
                         val_files: tuple[str, ...]
                         ) -> tuple[list[GameRecord], list[GameRecord]]:
    """按棋谱文件名（编号）划分固定验证集，验证局绝不进入训练集。"""
    val_names = set(val_files)
    train = [g for g in games if g.path.name not in val_names]
    val = [g for g in games if g.path.name in val_names]
    missing = val_names - {g.path.name for g in val}
    if missing:
        raise FileNotFoundError(f"固定验证棋谱缺失: {sorted(missing)}")
    if not train:
        raise ValueError("训练集为空")
    return train, val


def split_games(games: list[GameRecord], val_ratio: float = 0.2,
                seed: int = 42) -> tuple[list[GameRecord], list[GameRecord]]:
    """按局随机划分训练 / 验证集，返回 ``(train, val)``。"""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio 必须在 (0, 1) 之间")
    order = np.random.default_rng(seed).permutation(len(games))
    n_val = max(1, int(round(len(games) * val_ratio)))
    n_val = min(n_val, len(games) - 1)
    val_idx = set(order[:n_val].tolist())
    train = [g for i, g in enumerate(games) if i not in val_idx]
    val = [g for i, g in enumerate(games) if i in val_idx]
    return train, val


class KingdomDataset(Dataset):
    """``(特征, 动作, 合法掩码)`` 数据集；训练与验证均携带合法掩码。"""

    def __init__(self, x: np.ndarray, y: np.ndarray,
                 masks: np.ndarray | None = None):
        self.x = torch.from_numpy(x)
        self.y = torch.from_numpy(y)
        self.masks = torch.from_numpy(masks) if masks is not None else None
        self._empty_mask = torch.zeros(NUM_ACTIONS, dtype=torch.bool)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int):
        if self.masks is None:
            # 训练集不需要合法掩码；返回全 False 张量以兼容默认 collate
            return self.x[index], self.y[index], self._empty_mask
        return self.x[index], self.y[index], self.masks[index]


def default_qipu_dir() -> Path:
    """解析默认棋谱目录。**不做任何静默回退**（fail-fast）。

    优先级：命令行 ``--qipu-dir`` > 环境变量 ``KINGDOM_QIPU_DIR``。

    只有两种结果：
      * 返回一个确实存在、且里面有 ``*.sgf`` 的目录；
      * 直接抛异常，并把问题和修复方法写清楚。

    **绝不会**在找不到时偷偷改用仓库里的 ``cleanqipu/``：那份数据可能属于旧规则，
    静默回退会让训练在错误的数据上跑完而毫无提示。
    """
    env = os.environ.get("KINGDOM_QIPU_DIR")
    if not env:
        raise RuntimeError(
            "未指定棋谱目录。请设置环境变量 KINGDOM_QIPU_DIR，"
            "或在命令行用 --qipu-dir 指定。（不会回退到仓库内 cleanqipu/）")
    path = Path(env).expanduser()
    if not path.is_dir():
        raise RuntimeError(f"KINGDOM_QIPU_DIR={env!r} 不存在或不是目录。")
    if not any(path.glob("*.sgf")):
        raise RuntimeError(f"目录 {path} 下没有任何 *.sgf。")
    return path


def load_dataset(qipu_dir: Path, val_ratio: float = 0.2, seed: int = 42,
                 augment: bool = True, copies: int = 4,
                 extra_dirs: tuple[Path, ...] = (),
                 val_files: tuple[str, ...] = ()):
    """构建训练 / 验证数据集。

    ``val_files`` 非空时按文件名固定划分验证集（默认十个编号），
    否则沿用随机 ``val_ratio`` 划分以兼容旧脚本。
    训练集始终携带合法动作掩码，供掩码交叉熵使用；验证集保持原样。
    ``extra_dirs`` 中的棋谱只加入训练集，绝不进入验证集。
    """
    games, stats = load_games(qipu_dir)
    if val_files:
        train_games, val_games = split_games_by_files(games, val_files)
    else:
        train_games, val_games = split_games(games, val_ratio, seed)
    stats.val_files = [g.path.name for g in val_games]

    # 补充棋谱：与已有数据集去重后全部归入训练集
    seen = {_game_key(g) for g in games}
    extra_games: list[GameRecord] = []
    for directory in extra_dirs:
        directory = Path(directory)
        if not directory.is_dir():
            raise FileNotFoundError(f"补充棋谱目录不存在: {directory}")
        extra, _extra_stats = load_games(directory)
        stats.extra_files += len(extra)
        for game in extra:
            key = _game_key(game)
            if key in seen:
                stats.duplicates.append((game.path.name, "补充集内重复"))
                continue
            seen.add(key)
            extra_games.append(game)
    stats.extra_games = len(extra_games)
    stats.train_files = [g.path.name for g in train_games + extra_games]

    x_tr, y_tr, m_tr, counts_tr, bad_tr = build_arrays(
        train_games + extra_games)
    x_va, y_va, m_va, counts_va, bad_va = build_arrays(val_games)

    stats.skipped.extend(bad_tr + bad_va)
    stats.train_games = len(train_games) + len(extra_games) - len(bad_tr)
    stats.val_games = len(val_games) - len(bad_va)
    stats.train_samples = len(y_tr)
    stats.val_samples = len(y_va)
    stats.samples = len(y_tr) + len(y_va)

    # 平均合法动作数：衡量任务难度与随机基线
    all_masks = np.concatenate([m_tr, m_va]) if stats.samples else None
    if all_masks is not None:
        stats.mean_legal = float(all_masks.sum(axis=1).mean())
    counts = np.zeros(NUM_ACTIONS, dtype=np.int64)
    for idx in np.concatenate([y_tr, y_va]):
        counts[idx] += 1
    stats.class_counts = counts

    # 只用训练集做对称性增强，验证集保持原样；掩码随动作下标一起变换
    if augment and copies > 1:
        x_tr, y_tr, m_tr = augment_arrays(x_tr, y_tr, copies, m_tr)
        stats.augment_copies = max(1, min(copies, 4))
    stats.train_samples_aug = len(y_tr)

    return (KingdomDataset(x_tr, y_tr, m_tr),
            KingdomDataset(x_va, y_va, m_va),
            stats)


def _main() -> None:
    qipu_dir = default_qipu_dir()
    _, _, stats = load_dataset(qipu_dir)
    print("=== Dataset summary ===")
    for key, value in stats.as_dict().items():
        print(f"{key:>14}: {value}")
    print("val files:", stats.val_files)
    print("duplicate pairs:", stats.duplicates)
    if stats.class_counts is not None:
        touched = int((stats.class_counts > 0).sum())
        print("action classes touched:", touched, "/", NUM_ACTIONS)


if __name__ == "__main__":
    _main()

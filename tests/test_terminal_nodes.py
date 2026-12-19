# tests/test_terminal_nodes.py
"""「终局封死」的回归测试。可直接 `python tests/test_terminal_nodes.py` 运行。

背景（为什么要锁这个）
======================
MCTS 只在 `rollout()` 的叶子上检查终局。三种终局里：

    * 黑方吃满 11 子      —— 单调（后代局面必然还是终局）
    * 100 手无吃子        —— 旧规则（默认关闭，NO_CAPTURE_IS_WIN=True 才生效）
    * 黑方被围死          —— 合法走法天然为空，本来就走不下去
    * **三次重复判和**    —— **非单调**：局面指纹含盘面/行棋方/预备子/吃子数，
                             判和之后再往下走，后代指纹变了就不再是终局

旧实现给每个子节点无条件附上 `get_legal_moves(...)`，于是搜索会「越过」判和继续
展开，把本该是 0.5 的和棋算成某一方大优。实测（吃 10/11 子、下一手即判和）：
判和那一手 Q = 0.884、访问量占 1856/3000，引擎于是主动走进和棋。

本文件锁死三件事：
    1. 三次重复确实判和（规则侧）；
    2. `ai_mcts.child_untried()` 在终局返回空表、非终局正常返回；
    3. 真实搜索里，判和的那一手必须是叶子，且 Q 精确等于 0.5。
"""

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gotypes import Move, Player, Point
from goboard_slow import Board

import ai_mcts
import self_play

#: 一个 4 手循环：黑王 (2,2)<->(2,3)，白子 (4,1)<->(4,0)
CYCLE = (
    Move(Point(2, 2), Point(2, 3)),
    Move(Point(4, 1), Point(4, 0)),
    Move(Point(2, 3), Point(2, 2)),
    Move(Point(4, 0), Point(4, 1)),
)


def fresh_board() -> Board:
    """备用子清零的棋盘。

    白方预备子不清零时，局面指纹里的 `white_reserve` 每手都在变，
    任何局面都不可能重复 —— 这一点本身也值得知道。
    """
    board = Board(time_limits={Player.black: 10 ** 9, Player.white: 10 ** 9},
                  move_limits={Player.black: 0, Player.white: 0})
    board.stop_clock()
    board.white_reserve = 0
    board.white_reserve_initial = 0
    board._pos_cache = None
    board.state_counts = {board.position_key(): 1}
    return board


def board_at_second_occurrence() -> Board:
    """走到「当前局面已出现 2 次、白方再走一手即形成第 3 次」的状态。"""
    board = fresh_board()
    for move in (*CYCLE, *CYCLE[:3]):
        assert move in board.get_legal_moves(board.current_player), f"演示走法非法: {move}"
        board.do_move(move)
    return board


# ---------------------------------------------------------------- 规则侧
def test_threefold_repetition_is_draw():
    board = fresh_board()
    for _ in range(2):
        for move in CYCLE:
            board.do_move(move)
    assert board.repeat_count(board.position_key()) == 3
    over, winner = board.is_game_over(check_clock=False)
    assert over and winner is None, "三次重复应判和（winner=None）"


# ---------------------------------------------------------------- 入口函数
def test_no_capture_100_is_not_terminal_by_default():
    """新规则：连续 100 手无吃子不再判黑胜/终局（旧规则开关打开时跳过）。"""
    import goboard_slow
    if goboard_slow.NO_CAPTURE_IS_WIN:
        return
    board = fresh_board()
    assert board.get_legal_moves(Player.black), "初始局面黑方应有合法走法"
    board.no_capture_plies = goboard_slow.NO_CAPTURE_PLY_LIMIT + 1
    over, winner = board.is_game_over(check_clock=False)
    assert not over and winner is None, "无吃子 100 手不应当成终局/黑胜"

    from ds_board import DSBoard
    dsb = DSBoard.from_board(board)
    over2, winner2 = dsb.game_over()
    assert not over2 and winner2 == 0, "ds_board.game_over 应同步：无吃子 100 手不判终局"


def test_child_untried_normal_and_terminal():
    board = board_at_second_occurrence()
    assert board.repeat_count(board.position_key()) == 2
    assert board.current_player is Player.white
    assert ai_mcts.child_untried(board), "非终局局面应当返回未展开走法"

    board.do_move(CYCLE[3])                       # 形成第 3 次重复
    over, winner = board.is_game_over(check_clock=False)
    assert over and winner is None
    assert ai_mcts.child_untried(board) == [], "终局局面不应再给出未展开走法"


def test_child_untried_capture_win():
    """单调终局（吃满 11 子）也走同一处判断，行为不变。"""
    board = fresh_board()
    for row in range(9):
        for col in range(5):
            board.grid[row][col] = None
    board.grid[2][2] = Player.black
    board.grid[3][2] = Player.white
    board.white_captured = 10
    board.current_player = Player.black
    board._pos_cache = None
    board.state_counts = {board.position_key(): 1}

    jump = Move(Point(2, 2), Point(4, 2))
    assert jump in board.get_legal_moves(Player.black), "演示的跳吃应当合法"
    board.do_move(jump)
    assert board.white_captured == 11
    over, winner = board.is_game_over(check_clock=False)
    assert over and winner is Player.black
    assert ai_mcts.child_untried(board) == []


# ---------------------------------------------------------------- 搜索侧回归
def test_search_caps_terminal_child():
    """真实搜索里，判和的那一手必须退化成叶子，且 Q 精确等于 0.5。"""
    engine, _heuristics = self_play.build_engine("heuristic", "heuristic")
    board = board_at_second_occurrence()

    old_widen = ai_mcts.MCTS_WIDEN_C
    ai_mcts.MCTS_WIDEN_C = 1e6            # 全宽展开，确保判和那一手一定被访问到
    try:
        root, _sims = self_play.search(engine, board, board.current_player,
                                       sims=200, noise_eps=0.0,
                                       rng=random.Random(0))
    finally:
        ai_mcts.MCTS_WIDEN_C = old_widen

    child = root.children.get(CYCLE[3])
    assert child is not None, "判和的那一手应当被展开"
    assert child.untried == [], "终局子节点不应再有未展开走法"
    assert child.children == {}, "终局子节点不应被继续展开"
    if child.visits:
        q = child.value_sum / child.visits
        assert abs(q - 0.5) < 1e-9, f"判和子节点的 Q 应为 0.5，实际 {q:.3f}"


def main() -> int:
    tests = [(name, obj) for name, obj in sorted(globals().items())
             if name.startswith("test_") and callable(obj)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  [PASS] {name}")
        except AssertionError as exc:
            failed += 1
            print(f"  [FAIL] {name}: {exc}")
        except Exception as exc:                       # noqa: BLE001
            failed += 1
            print(f"  [ERROR] {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

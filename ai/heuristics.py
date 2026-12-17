from collections.abc import Callable

from core.board import Board
from core.lines import WINNING_LINES, CELL_WEIGHTS

BoardEvaluator = Callable[[Board, int], int]
DEFAULT_HEURISTIC = "tactical"

WIN_SCORE = 100_000
FORK_SCORE = 10_000
THREE_SCORE = 1_500
TWO_SCORE = 75
ONE_SCORE = 5
CELL_WEIGHT_FACTOR = 1

LINE_SCORES = (0, ONE_SCORE, TWO_SCORE, THREE_SCORE)


def _check_player(player):
    if player not in (1, -1):
        raise ValueError("for_player must be 1 (X) or -1 (O)")


def analyze_lines(cells, player):
    score = 0
    completion_cells = set()
    for line in WINNING_LINES:
        mine = opp = 0
        empty_cell = -1
        for c in line:
            v = cells[c]
            if v == player:
                mine += 1
            elif v == 0:
                empty_cell = c
            else:
                opp += 1
        if opp or mine == 0:
            continue
        if mine == 4:
            continue
        score += LINE_SCORES[mine]
        if mine == 3:
            completion_cells.add(empty_cell)
    return score, completion_cells


def has_fork(completion_cells):
    return len(completion_cells) >= 2


def spatial_score(cells, player):
    total = 0
    for i, v in enumerate(cells):
        if v == player:
            total += CELL_WEIGHTS[i]
        elif v != 0:
            total -= CELL_WEIGHTS[i]
    return total * CELL_WEIGHT_FACTOR


def _terminal_score(board: Board, for_player: int) -> int | None:
    _check_player(for_player)
    if board.winner != 0:
        return WIN_SCORE if board.winner == for_player else -WIN_SCORE
    if board.is_draw():
        return 0
    return None


def evaluate_board(board: Board, for_player: int) -> int:
    terminal = _terminal_score(board, for_player)
    if terminal is not None:
        return terminal

    cells = board.cells
    opponent = -for_player

    my_lines, my_threats = analyze_lines(cells, for_player)
    opp_lines, opp_threats = analyze_lines(cells, opponent)

    score = my_lines - opp_lines
    if has_fork(my_threats):
        score += FORK_SCORE
    if has_fork(opp_threats):
        score -= FORK_SCORE

    score += spatial_score(cells, for_player)
    return score


def evaluate_open_lines(board: Board, for_player: int) -> int:
    terminal = _terminal_score(board, for_player)
    if terminal is not None:
        return terminal

    my_lines, _ = analyze_lines(board.cells, for_player)
    opponent_lines, _ = analyze_lines(board.cells, -for_player)
    return my_lines - opponent_lines


HEURISTICS: dict[str, BoardEvaluator] = {
    DEFAULT_HEURISTIC: evaluate_board,
    "open-lines": evaluate_open_lines,
}

import unittest
from copy import deepcopy

from ai.alphabeta import AlphaBetaSearch
from ai.benchmark import SearchBenchmark
from ai.minimax import MinimaxSearch

from core.board import Board
from core.lines import WINNING_LINES, CELL_WEIGHTS
from ai.heuristics import (
    HEURISTICS, evaluate_board, evaluate_open_lines, analyze_lines, has_fork, spatial_score,
    WIN_SCORE, FORK_SCORE, THREE_SCORE, TWO_SCORE, ONE_SCORE,
)

X, O = 1, -1


def make_board(x_cells=(), o_cells=()):
    b = Board()
    for c in x_cells:
        b.cells[c] = X
    for c in o_cells:
        b.cells[c] = O
    b.move_count = len(x_cells) + len(o_cells)
    return b


class TestHeuristics(unittest.TestCase):

    def test_empty_board_is_zero(self):
        self.assertEqual(evaluate_board(Board(), X), 0)
        self.assertEqual(evaluate_board(Board(), O), 0)

    def test_win_and_loss(self):
        b = Board()
        for m in (0, 16, 1, 17, 2, 18, 3):
            self.assertTrue(b.make_move(m))
        self.assertEqual(b.winner, X)
        self.assertEqual(evaluate_board(b, X), WIN_SCORE)
        self.assertEqual(evaluate_board(b, O), -WIN_SCORE)

    def test_draw_is_zero(self):
        b = Board()
        b.move_count = 64
        self.assertTrue(b.is_draw())
        self.assertEqual(evaluate_board(b, X), 0)

    def test_invalid_player(self):
        with self.assertRaises(ValueError):
            evaluate_board(Board(), 0)

    def test_open_line_counts(self):
        line = (0, 1, 2, 3)
        s1, _ = analyze_lines(make_board([0]).cells, X)
        self.assertEqual(s1, ONE_SCORE * 7)

        s2, _ = analyze_lines(make_board([0, 1]).cells, X)
        self.assertGreater(s2, s1)

        s3, threats = analyze_lines(make_board([0, 1, 2]).cells, X)
        self.assertIn(3, threats)
        self.assertGreaterEqual(s3, THREE_SCORE)

    def test_three_scores_more_than_two_more_than_one(self):
        three = make_board([0, 1, 2])
        two = make_board([0, 1])
        one = make_board([0])
        self.assertGreater(evaluate_board(three, X), evaluate_board(two, X))
        self.assertGreater(evaluate_board(two, X), evaluate_board(one, X))

    def test_exact_line_values_on_isolated_line(self):
        three = make_board([0, 1, 2])
        blocked = make_board([0, 1, 2], [3])
        s_open, _ = analyze_lines(three.cells, X)
        s_blocked, threats = analyze_lines(blocked.cells, X)
        self.assertNotIn(3, threats)
        self.assertEqual(s_open - s_blocked, THREE_SCORE + 0)

    def test_blocked_line_is_worth_zero(self):
        b = make_board([0, 1], [2])
        for line in WINNING_LINES:
            if set(line) == {0, 1, 2, 3}:
                vals = {b.cells[c] for c in line}
                self.assertIn(X, vals)
                self.assertIn(O, vals)
        sx, tx = analyze_lines(b.cells, X)
        so, to = analyze_lines(b.cells, O)
        x_only = make_board([0, 1])
        sx_free, _ = analyze_lines(x_only.cells, X)
        self.assertLess(sx, sx_free)

    def test_fork_detected(self):
        b = make_board([0, 1, 2, 4, 8])
        _, threats = analyze_lines(b.cells, X)
        self.assertEqual(threats, {3, 12})
        self.assertTrue(has_fork(threats))
        self.assertGreaterEqual(evaluate_board(b, X), FORK_SCORE)
        self.assertLessEqual(evaluate_board(b, O), -FORK_SCORE)

    def test_same_gap_is_not_a_fork(self):
        b = make_board([0, 1, 2, 7, 11, 15])
        _, threats = analyze_lines(b.cells, X)
        self.assertEqual(threats, {3})
        self.assertFalse(has_fork(threats))

    def test_fork_beats_single_threat(self):
        single = make_board([0, 1, 2])
        fork = make_board([0, 1, 2, 4, 8])
        self.assertGreater(evaluate_board(fork, X),
                           evaluate_board(single, X) + FORK_SCORE - 1)

    def test_cell_weights_values(self):
        self.assertEqual(sorted(set(CELL_WEIGHTS)), [4, 7])
        self.assertEqual(sum(CELL_WEIGHTS), 304)

    def test_spatial_score(self):
        w7 = CELL_WEIGHTS.index(7)
        w4 = CELL_WEIGHTS.index(4)
        cells = make_board([w7], [w4]).cells
        self.assertEqual(spatial_score(cells, X), 7 - 4)
        self.assertEqual(spatial_score(cells, O), 4 - 7)

    def test_strong_cell_preferred(self):
        w7 = CELL_WEIGHTS.index(7)
        w4 = CELL_WEIGHTS.index(4)
        self.assertGreater(evaluate_board(make_board([w7]), X),
                           evaluate_board(make_board([w4]), X))

    def test_zero_sum_symmetry(self):
        b = make_board([0, 5, 10, 21, 42], [3, 12, 30, 40])
        self.assertEqual(evaluate_board(b, X), -evaluate_board(b, O))

    def test_opponent_threat_is_negative(self):
        b = make_board([20], [0, 1, 2])
        self.assertLess(evaluate_board(b, X), 0)
        self.assertGreater(evaluate_board(b, O), 0)

    def test_does_not_modify_board(self):
        b = make_board([0, 1, 2], [16, 17])
        before = (list(b.cells), b.current_player, b.move_count, b.winner)
        evaluate_board(b, X)
        self.assertEqual(before,
                         (b.cells, b.current_player, b.move_count, b.winner))

    def test_open_lines_omits_fork_and_positional_bonus(self):
        board = make_board([0, 1, 2, 4, 8])
        baseline = evaluate_open_lines(board, X)
        line_score, _ = analyze_lines(board.cells, X)
        self.assertEqual(baseline, line_score)
        self.assertEqual(evaluate_open_lines(board, O), -baseline)
        self.assertEqual(
            evaluate_board(board, X) - baseline, FORK_SCORE + spatial_score(board.cells, X),
        )

    def test_open_lines_uses_terminal_scores(self):
        board = Board()
        for move in (0, 16, 1, 17, 2, 18, 3):
            self.assertTrue(board.make_move(move))
        self.assertEqual(evaluate_open_lines(board, X), WIN_SCORE)
        self.assertEqual(evaluate_open_lines(board, O), -WIN_SCORE)
        draw = Board()
        draw.move_count = 64
        self.assertEqual(evaluate_open_lines(draw, X), 0)


class TestSearchHeuristics(unittest.TestCase):
    def test_both_algorithms_use_each_heuristic_and_agree_at_equal_depth(self):
        board = Board()
        for move in (21, 0):
            self.assertTrue(board.make_move(move))
        snapshot = deepcopy(vars(board))
        benchmark = SearchBenchmark(MinimaxSearch, AlphaBetaSearch)
        scores = {}
        for name, evaluator in HEURISTICS.items():
            with self.subTest(heuristic=name):
                results = benchmark.run(
                    board, max_depth=2, order_moves=False, trials=1, evaluator=evaluator,
                )
                self.assertTrue(results["same_move"])
                self.assertEqual(results["minimax_score"], results["alphabeta_score"])
                self.assertLess(results["alphabeta_nodes"], results["minimax_nodes"])
                self.assertEqual(vars(board), snapshot)
                scores[name] = results["minimax_score"]
        self.assertNotEqual(scores["tactical"], scores["open-lines"])

    def test_search_restores_position_if_evaluator_raises(self):
        def failing_evaluator(board, player):
            raise RuntimeError("test evaluator failed")

        board = Board()
        board.make_move(21)
        snapshot = deepcopy(vars(board))
        for search_cls in (MinimaxSearch, AlphaBetaSearch):
            with self.subTest(search=search_cls.__name__):
                with self.assertRaisesRegex(RuntimeError, "test evaluator failed"):
                    search_cls(max_depth=2, evaluator=failing_evaluator).find_best_move(board)
                self.assertEqual(vars(board), snapshot)


if __name__ == "__main__":
    unittest.main()

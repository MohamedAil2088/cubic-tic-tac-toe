import unittest
from core.board import Board
from io import StringIO
from contextlib import redirect_stdout


class TestBoard(unittest.TestCase):

    def setUp(self):
        self.board = Board()

    def test_initial_board(self):
        self.assertEqual(len(self.board.cells), 64)
        self.assertEqual(self.board.current_player, 1)
        self.assertEqual(self.board.move_count, 0)

    def test_make_move(self):
        result = self.board.make_move(5)

        self.assertTrue(result)
        self.assertEqual(self.board.cells[5], 1)
        self.assertEqual(self.board.current_player, -1)
        self.assertEqual(self.board.move_count, 1)

    def test_invalid_move(self):
        self.assertFalse(self.board.make_move(64))
        self.assertFalse(self.board.make_move(-1))

    def test_occupied_cell(self):
        self.board.make_move(5)

        self.assertFalse(self.board.make_move(5))
        self.assertEqual(self.board.move_count, 1)

    def test_undo_move(self):
        self.board.make_move(5)
        result = self.board.undo_move(5)

        self.assertTrue(result)
        self.assertEqual(self.board.cells[5], 0)
        self.assertEqual(self.board.current_player, 1)
        self.assertEqual(self.board.move_count, 0)

    def test_check_winner(self):
        for index in [0, 1, 2]:
            self.board.make_move(index)
            self.board.make_move(index + 4)

        self.board.make_move(3)

        self.assertEqual(self.board.winner, 1)
        self.assertEqual(self.board.check_winner(3), 1)

    def test_is_game_over(self):
        self.assertFalse(self.board.is_game_over())
        self.assertFalse(self.board.is_draw())

    def test_render_ascii(self):
        output = StringIO()

        with redirect_stdout(output):
            self.board.render_ascii()

        self.assertIn("Layer 0:", output.getvalue())
        self.assertIn("Layer 3:", output.getvalue())

    def test_no_move_after_win(self):
        for index in [0, 1, 2]:
            self.board.make_move(index)
            self.board.make_move(index + 4)

        self.board.make_move(3)

        self.assertEqual(self.board.winner, 1)
        self.assertFalse(self.board.make_move(8))

    def test_undo_old_move(self):
        self.board.make_move(5)
        self.board.make_move(6)

        result = self.board.undo_move(5)

        self.assertFalse(result)
        self.assertEqual(self.board.cells[5], 1)
        self.assertEqual(self.board.cells[6], -1)
        self.assertEqual(self.board.move_count, 2)

    def test_undo_winning_move(self):
        for index in [0, 1, 2]:
            self.board.make_move(index)
            self.board.make_move(index + 4)

        self.board.make_move(3)

        self.assertEqual(self.board.winner, 1)

        result = self.board.undo_move(3)

        self.assertTrue(result)
        self.assertEqual(self.board.winner, 0)
        self.assertEqual(self.board.cells[3], 0)
        self.assertEqual(self.board.current_player, 1)

    


if __name__ == "__main__":
    unittest.main()
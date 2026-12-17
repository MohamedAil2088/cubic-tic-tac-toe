import importlib.util
import subprocess
import sys
import time
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch

from ai.alphabeta import AlphaBetaSearch


def descendant_widgets(widget):
    for child in widget.winfo_children():
        yield child
        yield from descendant_widgets(child)


class TestCubicGui(unittest.TestCase):
    def setUp(self):
        try:
            import tkinter as tk
        except ImportError:
            self.skipTest("Tkinter is unavailable")

        self.assertIsNotNone(importlib.util.find_spec("gui"), "Desktop GUI is missing")
        from gui.app import CubicApp

        try:
            self.root = tk.Tk()
        except tk.TclError as error:
            if "display" not in str(error).lower():
                raise
            self.skipTest(f"No desktop display: {error}")
        self.root.withdraw()
        self.app = CubicApp(self.root)
        self.addCleanup(self.app.close)

    def wait_for_ai(self):
        deadline = time.monotonic() + 5
        while self.app.last_ai_move is None and time.monotonic() < deadline:
            self.root.update()
            time.sleep(0.01)
        self.assertIsNotNone(self.app.last_ai_move, self.app.status.get())

    def test_click_in_third_layer_then_ai_replies(self):
        app = self.app
        self.assertEqual(len(app.cells), 64)
        self.assertEqual(tuple(app.algorithm_picker["values"]), ("Alpha-Beta", "Minimax"))
        self.assertEqual(app.algorithm.get(), "Alpha-Beta")
        self.assertEqual(tuple(app.heuristic_picker["values"]), ("tactical", "open-lines"))
        self.assertEqual(app.heuristic.get(), "tactical")
        app.heuristic_picker.current(1)

        app.cells[36].invoke()
        self.assertEqual(app.board.cells[36], 1)
        self.assertEqual(app.cells[36]["text"], "X")
        self.assertIn("thinking", app.status.get())
        self.assertTrue(app.heuristic_picker.instate(("disabled",)))
        self.assertTrue(all(button["state"] == "disabled" for button in app.cells.values()))
        app.cells[0].invoke()
        self.assertEqual(app.board.move_count, 1)

        self.wait_for_ai()
        move = app.last_ai_move
        self.assertEqual(app.board.move_count, 2)
        self.assertEqual(app.board.cells[move], -1)
        self.assertEqual(app.cells[move]["text"], "O")
        self.assertIn(f"(x={move % 4}, y={move // 4 % 4}, z={move // 16})", app.details.get())
        self.assertIn("open-lines", app.details.get())
        self.assertTrue(app.heuristic_picker.instate(("readonly", "!disabled")))
        empty = next(index for index, mark in enumerate(app.board.cells) if not mark)
        self.assertEqual(app.cells[empty]["state"], "normal")
        self.assertNotEqual(app.cells[move]["bg"], app.cells[36]["bg"])

    def test_ai_wins_across_layers_and_new_game_clears_round(self):
        app = self.app
        app.algorithm_picker.current(1)
        for move in (0, 15, 1, 30, 4, 60):
            self.assertTrue(app.board.make_move(move))
        app.cells[5].invoke()
        self.wait_for_ai()

        self.assertEqual(app.last_ai_move, 45)
        self.assertEqual(app.winning_line, (15, 30, 45, 60))
        self.assertIn("AI (O) wins", app.status.get())
        self.assertIn("Minimax", app.details.get())
        self.assertEqual(len({app.cells[i]["bg"] for i in (15, 30, 60)}), 1)
        self.assertNotEqual(app.cells[15]["bg"], app.cells[5]["bg"])
        self.assertNotEqual(app.cells[45]["bg"], app.cells[15]["bg"])
        self.assertTrue(all(button["state"] == "disabled" for button in app.cells.values()))

        app.reset_button.invoke()
        self.assertEqual(app.board.move_count, 0)
        self.assertIsNone(app.last_ai_move)
        self.assertFalse(app.winning_line)
        self.assertNotIn("45", app.details.get())
        self.assertNotIn("Winning", app.details.get())
        self.assertEqual(app.algorithm.get(), "Minimax")
        self.assertTrue(all(button["state"] == "normal" for button in app.cells.values()))

    def test_long_move_details_fit_at_minimum_width(self):
        self.root.deiconify()
        self.root.geometry(f"{self.root.minsize()[0]}x{self.root.winfo_reqheight()}")
        self.app.details.set(
            "Alpha-Beta played at (x=1, y=3, z=2)  |  22,000 positions  |  1600 ms"
            "  |  Winning move."
        )
        self.root.update()

        label = next(
            widget for widget in descendant_widgets(self.root)
            if widget.winfo_class() == "Label"
            and str(widget["textvariable"]) == str(self.app.details)
        )
        self.assertGreaterEqual(label.winfo_width(), label.winfo_reqwidth())
        self.assertGreaterEqual(label.winfo_height(), label.winfo_reqheight())

    def test_short_window_can_scroll_to_bottom_layers(self):
        self.root.deiconify()
        self.root.geometry(f"{self.root.minsize()[0]}x420")
        self.root.update()
        board_view = next(
            (widget for widget in descendant_widgets(self.root) if widget.winfo_class() == "Canvas"),
            None,
        )
        self.assertIsNotNone(board_view, "Board needs a scrolling area in a short window")
        self.assertLess(board_view.yview()[1], 1.0)
        board_view.yview_moveto(1)
        self.assertEqual(board_view.yview()[1], 1.0)

    def test_closing_does_not_wait_for_search_to_finish(self):
        started, release, finished = Event(), Event(), Event()

        def slow_search(_search, _board):
            started.set()
            release.wait(3)
            finished.set()
            return 1

        with patch.object(AlphaBetaSearch, "find_best_move", slow_search):
            try:
                self.app.cells[0].invoke()
                self.assertTrue(started.wait(1))
                self.assertFalse(finished.is_set())
                self.app.close()
                self.assertFalse(finished.is_set())
            finally:
                release.set()
                if started.is_set():
                    finished.wait(1)


class TestGuiEntryPoint(unittest.TestCase):
    def assert_cli_fallback(self, simulate_problem):
        result = subprocess.run(
            [
                sys.executable, "-B", "-c",
                "import runpy, sys\n" + simulate_problem + "\n"
                "runpy.run_path('main.py', run_name='__main__')",
            ],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=5,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Tkinter", result.stdout)
        self.assertIn("python main.py --cli", result.stdout)

    def test_missing_tkinter_prints_cli_instructions(self):
        self.assert_cli_fallback("sys.modules['tkinter'] = None")

    def test_tk_dll_load_failure_prints_cli_instructions(self):
        self.assert_cli_fallback(
            "class BrokenTk:\n"
            "    def find_spec(self, fullname, path, target=None):\n"
            "        if fullname == '_tkinter':\n"
            "            raise ImportError('DLL load failed', name=fullname)\n"
            "sys.meta_path.insert(0, BrokenTk())"
        )

import tkinter as tk
from copy import deepcopy
from queue import Empty, Queue
from threading import Thread
from tkinter import ttk

from ai.alphabeta import AlphaBetaSearch
from ai.heuristics import DEFAULT_HEURISTIC, HEURISTICS
from ai.minimax import MinimaxSearch
from core.board import Board
from core.lines import LINES_PER_CELL, WINNING_LINES, from_index, to_index

HUMAN, COMPUTER = 1, -1
ALPHA_BETA, MINIMAX = "Alpha-Beta", "Minimax"
BACKGROUND, PANEL, CELL = "#101827", "#1a2638", "#24344c"
INK, MUTED = "#f3f6fb", "#b6c4d7"
X_COLOR, O_COLOR = "#8ccfff", "#ffd18a"
LAST_MOVE, WINNING_CELL, WINNING_AI_MOVE = "#604a2c", "#235943", "#367f59"


def _label(parent, text="", *, size=10, color=INK, bold=False, **options):
    return tk.Label(
        parent, text=text, bg=parent["bg"], fg=color,
        font=("Segoe UI", size, "bold" if bold else "normal"), **options,
    )


def _search_turn(
    board: Board, algorithm: str, results: Queue, heuristic: str = DEFAULT_HEURISTIC,
) -> None:
    try:
        evaluator = HEURISTICS[heuristic]
        search = (
            AlphaBetaSearch(max_depth=3, evaluator=evaluator)
            if algorithm == ALPHA_BETA
            else MinimaxSearch(max_depth=2, evaluator=evaluator)
        )
        move = search.find_best_move(board)
        if move is None:
            results.put((None, "The search returned no legal move."))
            return
        x, y, z = from_index(move)
        details = (
            f"{algorithm} played at (x={x}, y={y}, z={z})"
            f"  |  {heuristic}  |  {search.nodes_evaluated:,} positions"
            f"  |  {search.last_search_time_ms:.0f} ms"
        )
        results.put((move, details))
    except Exception as error:
        results.put((None, f"Search error: {error}"))


class CubicApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Cubic Tic-Tac-Toe")
        self.root.configure(bg=BACKGROUND)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.algorithm = tk.StringVar(root, ALPHA_BETA)
        self.heuristic = tk.StringVar(root, DEFAULT_HEURISTIC)
        self.status = tk.StringVar(root)
        self.details = tk.StringVar(root)
        self.cells: dict[int, tk.Button] = {}
        self._results: Queue[tuple[int | None, str]] = Queue()
        self._poll_id: str | None = None
        self._thinking = False
        self._closed = False

        self._build_ui()
        self.new_game()
        self.root.update_idletasks()
        width = self.root.winfo_reqwidth()
        height = min(self.root.winfo_reqheight(), max(300, self.root.winfo_screenheight() - 100))
        self.root.geometry(f"{width}x{height}")
        self.root.minsize(width, min(420, height))

    def _build_ui(self) -> None:
        layout = tk.Frame(self.root, bg=BACKGROUND, padx=20, pady=16)
        layout.pack(fill="both", expand=True)
        _label(layout, "CUBIC TIC-TAC-TOE", size=19, bold=True).pack(anchor="w")
        _label(
            layout, "4 x 4 x 4  |  Click an empty cell. Make four in a line to win.",
            color=MUTED,
        ).pack(anchor="w", pady=(2, 10))

        controls = tk.Frame(layout, bg=BACKGROUND)
        controls.pack(fill="x")
        _label(controls, "AI algorithm:").pack(side="left", padx=(0, 8))
        self.algorithm_picker = ttk.Combobox(
            controls, values=(ALPHA_BETA, MINIMAX), textvariable=self.algorithm,
            width=12, state="readonly",
        )
        self.algorithm_picker.pack(side="left")
        self.reset_button = ttk.Button(controls, text="New Game", command=self.new_game)
        self.reset_button.pack(side="right")

        evaluation = tk.Frame(layout, bg=BACKGROUND)
        evaluation.pack(fill="x", pady=(4, 0))
        _label(evaluation, "Heuristic:").pack(side="left", padx=(0, 8))
        self.heuristic_picker = ttk.Combobox(
            evaluation, values=tuple(HEURISTICS), textvariable=self.heuristic,
            width=12, state="readonly",
        )
        self.heuristic_picker.pack(side="left")

        legend = tk.Frame(layout, bg=BACKGROUND)
        legend.pack(anchor="w", pady=(8, 6))
        _label(legend, "X  You", color=X_COLOR, bold=True).pack(side="left")
        _label(legend, "O  Computer", color=O_COLOR, bold=True).pack(side="left", padx=(12, 16))
        _label(legend, "Columns: x   Rows: y", color=MUTED).pack(side="left")

        footer = tk.Frame(layout, bg=PANEL, padx=10, pady=6)
        footer.pack(side="bottom", fill="x", pady=(8, 0))
        _label(footer, textvariable=self.status, size=12, bold=True).pack(anchor="w")
        details = _label(
            footer, textvariable=self.details, color=MUTED, justify="left", anchor="w",
        )
        details.pack(fill="x", pady=(2, 0))
        footer.bind("<Configure>", lambda event: details.configure(wraplength=max(1, event.width - 24)))

        self._build_board_view(layout)

    def _build_board_view(self, parent) -> None:
        board_area = tk.Frame(parent, bg=BACKGROUND)
        board_area.pack(fill="both", expand=True)
        viewport = tk.Canvas(board_area, bg=BACKGROUND, highlightthickness=0, yscrollincrement=20)
        scrollbar = ttk.Scrollbar(board_area, orient="vertical", command=viewport.yview)
        scrollbar.pack(side="right", fill="y")
        viewport.configure(yscrollcommand=scrollbar.set)
        viewport.pack(side="left", fill="both", expand=True)

        layers = tk.Frame(viewport, bg=BACKGROUND)
        window = viewport.create_window(0, 0, window=layers, anchor="n")
        for z in range(4):
            self._build_layer(layers, z)
        layers.update_idletasks()
        viewport.configure(width=layers.winfo_reqwidth(), height=layers.winfo_reqheight())
        layers.bind(
            "<Configure>",
            lambda event: viewport.configure(scrollregion=(0, 0, event.width, event.height)),
        )
        viewport.bind("<Configure>", lambda event: viewport.coords(window, event.width // 2, 0))

        def scroll_board(event):
            widget = str(event.widget)
            if widget == str(viewport) or widget.startswith(f"{viewport}."):
                viewport.yview_scroll(-int(event.delta / 120), "units")

        self.root.bind("<MouseWheel>", scroll_board)

    def _build_layer(self, parent, z: int) -> None:
        layer = tk.Frame(parent, bg=PANEL, padx=8, pady=6)
        layer.grid(row=z // 2, column=z % 2, padx=4, pady=4)
        _label(layer, f"Layer {z}  (z={z})", bold=True).grid(
            row=0, column=0, columnspan=5, sticky="w",
        )
        for coordinate in range(4):
            _label(layer, str(coordinate), color=MUTED).grid(row=1, column=coordinate + 1)
            _label(layer, str(coordinate), color=MUTED, width=2).grid(
                row=coordinate + 2, column=0,
            )
        for y in range(4):
            for x in range(4):
                index = to_index(x, y, z)
                button = tk.Button(
                    layer, width=3, height=1, bg=CELL, activebackground="#385273",
                    font=("Segoe UI", 13, "bold"), relief="flat", borderwidth=0,
                    command=lambda cell=index: self._play_cell(cell),
                )
                button.grid(row=y + 2, column=x + 1, padx=2, pady=2)
                self.cells[index] = button

    def new_game(self) -> None:
        if self._thinking:
            return
        self.board = Board()
        self.last_ai_move: int | None = None
        self.winning_line: tuple[int, ...] = ()
        self.status.set("Your turn (X)")
        self.details.set("")
        self._render()

    def _render(self) -> None:
        can_play = (
            not self._thinking and self.board.current_player == HUMAN
            and not self.board.is_game_over()
        )
        for index, button in self.cells.items():
            mark = self.board.cells[index]
            symbol, color = ("X", X_COLOR) if mark == HUMAN else ("O", O_COLOR) if mark else ("", INK)
            background = CELL
            if index in self.winning_line:
                background = WINNING_AI_MOVE if index == self.last_ai_move else WINNING_CELL
            elif index == self.last_ai_move:
                background = LAST_MOVE
            button.configure(
                text=symbol, bg=background, fg=color, disabledforeground=color,
                state="normal" if can_play and not mark else "disabled",
            )
        self.algorithm_picker.configure(state="disabled" if self._thinking else "readonly")
        self.heuristic_picker.configure(state="disabled" if self._thinking else "readonly")
        self.reset_button.configure(state="disabled" if self._thinking else "normal")

    def _play_cell(self, index: int) -> None:
        if self._thinking or self.board.current_player != HUMAN or not self.board.make_move(index):
            return
        if self.board.is_game_over():
            self._finish_turn(index)
            return

        algorithm = self.algorithm.get()
        heuristic = self.heuristic.get()
        self._thinking = True
        self.status.set(f"{algorithm} is thinking...")
        self._render()
        Thread(
            target=_search_turn, args=(deepcopy(self.board), algorithm, self._results, heuristic),
            daemon=True,
        ).start()
        self._poll_id = self.root.after(25, self._poll_search)

    def _poll_search(self) -> None:
        self._poll_id = None
        try:
            move, details = self._results.get_nowait()
        except Empty:
            self._poll_id = self.root.after(25, self._poll_search)
            return

        self._thinking = False
        if move is None or not self.board.make_move(move):
            self.status.set("AI could not play. Start a new game.")
            self.details.set(details if move is None else "The search returned an invalid move.")
            self._render()
            return

        self.last_ai_move = move
        self.details.set(details + ("  |  Winning move." if self.board.winner == COMPUTER else ""))
        self._finish_turn(move)

    def _finish_turn(self, move: int) -> None:
        winner = self.board.winner
        if winner:
            for line_id in LINES_PER_CELL[move]:
                line = WINNING_LINES[line_id]
                if all(self.board.cells[cell] == winner for cell in line):
                    self.winning_line = line
                    break
            self.status.set("You (X) win!" if winner == HUMAN else "AI (O) wins!")
        elif self.board.is_draw():
            self.status.set("Draw! All 64 cells are filled.")
        else:
            self.status.set("Your turn (X)")
        self._render()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._poll_id is not None:
            self.root.after_cancel(self._poll_id)
            self._poll_id = None
        self.root.destroy()


def launch_gui() -> None:
    root = tk.Tk()
    CubicApp(root)
    root.mainloop()

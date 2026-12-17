import argparse

from ai.alphabeta import AlphaBetaSearch
from ai.benchmark import SearchBenchmark
from ai.heuristics import BoardEvaluator, DEFAULT_HEURISTIC, HEURISTICS, evaluate_board
from ai.minimax import MinimaxSearch
from core.board import Board
from core.lines import from_index, to_index

HUMAN_X = 1
AI_O = -1


def build_ai(algorithm: str, depth: int, *, evaluator: BoardEvaluator = evaluate_board):
    algo = algorithm.lower()
    if algo in ("ab", "alphabeta", "alpha-beta"):
        return AlphaBetaSearch(max_depth=depth, evaluator=evaluator), "Alpha-Beta"
    return MinimaxSearch(max_depth=depth, evaluator=evaluator), "Minimax"


def run_cli_mode(
    depth: int = 3, algorithm: str = "alphabeta", heuristic: str = DEFAULT_HEURISTIC,
) -> None:
    board = Board()
    ai, algo_label = build_ai(algorithm, depth, evaluator=HEURISTICS[heuristic])

    print("=== 4x4x4 Cubic Tic-Tac-Toe (CLI Mode) ===")
    print(f"Algorithm: {algo_label} (depth={depth}, heuristic={heuristic})")
    print("You are 'X' | AI is 'O'")
    print("Enter moves as: x y z  (each from 0 to 3, e.g. '0 0 0') or 'q' to quit.\n")

    while not board.is_game_over():
        board.render_ascii()
        print()

        if board.current_player == HUMAN_X:
            raw = input("Your move (x y z): ").strip().lower()
            if raw in ("q", "quit", "exit"):
                print("Game exited.")
                return
            try:
                parts = [int(p) for p in raw.split()]
                if len(parts) != 3:
                    raise ValueError
                idx = to_index(parts[0], parts[1], parts[2])
                if not board.make_move(idx):
                    print("Cell already occupied or invalid! Try again.\n")
                    continue
            except ValueError:
                print("Invalid input! Enter 3 integers between 0 and 3 (e.g., 1 2 0).\n")
                continue
        else:
            print(f"AI ({algo_label} depth={depth}) is thinking...")
            move = ai.find_best_move(board)
            if move is not None:
                board.make_move(move)
                x, y, z = from_index(move)
                extra = ""
                if hasattr(ai, "pruned_branches"):
                    extra = f" | Pruned: {ai.pruned_branches:,}"
                print(
                    f"AI played at (x={x}, y={y}, z={z}) | "
                    f"Nodes: {ai.nodes_evaluated:,}{extra} | "
                    f"Time: {ai.last_search_time_ms:.1f} ms | "
                    f"Eval: {ai.last_best_score}\n"
                )

    board.render_ascii()
    print("\n=== GAME OVER ===")
    if board.winner == HUMAN_X:
        print("Congratulations! You (X) won!")
    elif board.winner == AI_O:
        print("AI (O) wins!")
    else:
        print("It's a draw!")


def run_benchmark_mode(depths=(1, 2), trials: int = 3) -> None:
    depths = tuple(depths)
    print(f"=== 4x4x4 Minimax vs. Alpha-Beta Benchmark ({trials} trials per setting) ===")
    positions = {
        "Opening": (21, 0),
        "Fork opportunity": (1, 21, 2, 23, 4, 42, 8, 54),
        "Contested midgame": (27, 37, 9, 42, 10, 38, 52, 47, 51, 60, 2, 34),
    }
    bench = SearchBenchmark(MinimaxSearch, AlphaBetaSearch)
    for position, moves in positions.items():
        board = Board()
        for move in moves:
            board.make_move(move)
        print(f"\n{position}, move history (X first): {moves}")
        for depth in depths:
            for heuristic, evaluator in HEURISTICS.items():
                print(f"\nHeuristic: {heuristic}")
                results = bench.run(
                    board, max_depth=depth, order_moves=False, trials=trials, evaluator=evaluator,
                )
                bench.print_report(results)


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Play or benchmark Cubic Tic-Tac-Toe.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cli", action="store_true", help="play in the terminal")
    mode.add_argument("--benchmark", action="store_true", help="compare both searches and both heuristics")
    parser.add_argument("--depth", type=_positive_int, help="plies to search (CLI: 3, benchmark: 1 and 2)")
    parser.add_argument("--algo", default="alphabeta", help="CLI algorithm (alphabeta or minimax)")
    parser.add_argument("--heuristic", choices=HEURISTICS, default=DEFAULT_HEURISTIC, help="CLI evaluation")
    parser.add_argument("--trials", type=_positive_int, default=3, help="repetitions per benchmark setting")
    args = parser.parse_args()

    if args.benchmark:
        run_benchmark_mode(depths=(1, 2) if args.depth is None else (args.depth,), trials=args.trials)
    elif args.cli:
        run_cli_mode(depth=args.depth or 3, algorithm=args.algo, heuristic=args.heuristic)
    else:
        try:
            from gui.app import launch_gui
        except ImportError as error:
            if error.name not in ("tkinter", "_tkinter"):
                raise
            print("Tkinter is unavailable. To play in the terminal: python main.py --cli")
        else:
            launch_gui()

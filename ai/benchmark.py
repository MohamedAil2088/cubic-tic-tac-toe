import copy
import time

from ai.heuristics import BoardEvaluator


class SearchBenchmark:
    def __init__(self, minimax_cls, alphabeta_cls):
        self.minimax_cls = minimax_cls
        self.alphabeta_cls = alphabeta_cls

    def run(
        self,
        board,
        max_depth: int = 3,
        order_moves: bool = True,
        trials: int = 3,
        *,
        evaluator: BoardEvaluator | None = None,
    ) -> dict:
        if trials < 1:
            raise ValueError("trials must be at least 1")
        search_options = {"evaluator": evaluator} if evaluator is not None else {}
        mm_times = []
        ab_times = []
        mm_nodes = 0
        ab_nodes = 0
        mm_move = None
        ab_move = None
        mm_score = 0
        ab_score = 0
        pruned_branches = 0

        for _ in range(trials):
            mm_board = copy.deepcopy(board)
            mm_search = self.minimax_cls(max_depth=max_depth, **search_options)
            t0 = time.perf_counter()
            mm_move = mm_search.find_best_move(mm_board)
            mm_elapsed_ms = (time.perf_counter() - t0) * 1000
            mm_times.append(mm_elapsed_ms)
            mm_nodes = mm_search.nodes_evaluated
            mm_score = mm_search.last_best_score

            ab_board = copy.deepcopy(board)
            ab_search = self.alphabeta_cls(
                max_depth=max_depth,
                order_moves=order_moves,
                **search_options,
            )
            t0 = time.perf_counter()
            ab_move = ab_search.find_best_move(ab_board)
            ab_elapsed_ms = (time.perf_counter() - t0) * 1000
            ab_times.append(ab_elapsed_ms)
            ab_nodes = ab_search.nodes_evaluated
            ab_score = ab_search.last_best_score
            pruned_branches = ab_search.pruned_branches

        mm_avg_ms = sum(mm_times) / len(mm_times)
        ab_avg_ms = sum(ab_times) / len(ab_times)

        node_reduction_pct = (
            ((mm_nodes - ab_nodes) / mm_nodes) * 100.0 if mm_nodes > 0 else 0.0
        )
        speedup = (mm_avg_ms / ab_avg_ms) if ab_avg_ms > 0 else float("inf")

        return {
            "max_depth": max_depth,
            "order_moves": order_moves,
            "minimax_move": mm_move,
            "alphabeta_move": ab_move,
            "same_move": mm_move == ab_move,
            "minimax_score": mm_score,
            "alphabeta_score": ab_score,
            "minimax_nodes": mm_nodes,
            "alphabeta_nodes": ab_nodes,
            "node_reduction_pct": round(node_reduction_pct, 2),
            "pruned_branches": pruned_branches,
            "minimax_avg_ms": round(mm_avg_ms, 3),
            "alphabeta_avg_ms": round(ab_avg_ms, 3),
            "speedup_x": round(speedup, 2),
        }

    def print_report(self, results: dict) -> None:
        print(f"=== Benchmark (depth={results['max_depth']}, order_moves={results['order_moves']}) ===")
        print(f"Best Move : Minimax={results['minimax_move']} | Alpha-Beta={results['alphabeta_move']} (match={results['same_move']})")
        print(f"Best Score: Minimax={results['minimax_score']} | Alpha-Beta={results['alphabeta_score']}")
        print(f"Nodes Eval: Minimax={results['minimax_nodes']} | Alpha-Beta={results['alphabeta_nodes']}")
        print(f"Tree Cut  : {results['node_reduction_pct']}% fewer evaluations (cutoffs: {results['pruned_branches']})")
        print(f"Avg Time  : Minimax={results['minimax_avg_ms']} ms | Alpha-Beta={results['alphabeta_avg_ms']} ms")
        print(f"Time ratio: {results['speedup_x']}x (Minimax / Alpha-Beta)")

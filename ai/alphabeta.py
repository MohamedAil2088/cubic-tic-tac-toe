import time
from core.board import Board
from core.lines import CELL_WEIGHTS
from ai.heuristics import BoardEvaluator, WIN_SCORE, evaluate_board


class AlphaBetaSearch:
    def __init__(
        self,
        max_depth: int = 3,
        order_moves: bool = True,
        *,
        evaluator: BoardEvaluator = evaluate_board,
    ):
        if max_depth < 1:
            raise ValueError("max_depth must be at least 1")
        self.max_depth = max_depth
        self.order_moves = order_moves
        self.evaluator = evaluator
        self.nodes_evaluated = 0
        self.pruned_branches = 0
        self.last_search_time_ms = 0.0
        self.last_best_score = 0

    def _get_valid_moves(self, board: Board) -> list[int]:
        if board.is_game_over():
            return []
        moves = [i for i, val in enumerate(board.cells) if val == 0]
        if self.order_moves:
            moves.sort(key=lambda idx: CELL_WEIGHTS[idx], reverse=True)
        return moves

    def find_best_move(self, board: Board) -> int | None:
        start_time = time.perf_counter()
        self.nodes_evaluated = 0
        self.pruned_branches = 0
        self.last_search_time_ms = 0.0
        self.last_best_score = 0

        ai_player = board.current_player
        valid_moves = self._get_valid_moves(board)
        if not valid_moves:
            return None

        for move in valid_moves:
            board.make_move(move)
            is_win = (board.winner == ai_player)
            board.undo_move(move)
            if is_win:
                self.nodes_evaluated += 1
                self.last_best_score = WIN_SCORE
                self.last_search_time_ms = (time.perf_counter() - start_time) * 1000
                return move

        best_score = -float("inf")
        best_move = valid_moves[0]
        alpha = -float("inf")
        beta = float("inf")

        for move in valid_moves:
            board.make_move(move)
            try:
                score = self._alphabeta(
                    board=board,
                    depth=self.max_depth - 1,
                    alpha=alpha,
                    beta=beta,
                    is_maximizing=False,
                    ai_player=ai_player,
                )
            finally:
                board.undo_move(move)

            if score > best_score:
                best_score = score
                best_move = move

            if best_score > alpha:
                alpha = best_score

        self.last_best_score = int(best_score)
        self.last_search_time_ms = (time.perf_counter() - start_time) * 1000
        return best_move

    def _alphabeta(
        self,
        board: Board,
        depth: int,
        alpha: float,
        beta: float,
        is_maximizing: bool,
        ai_player: int,
    ) -> float:
        if depth == 0 or board.is_game_over():
            self.nodes_evaluated += 1
            base_score = self.evaluator(board, ai_player)
            if board.winner == ai_player:
                return base_score + depth
            elif board.winner == -ai_player:
                return base_score - depth
            return base_score

        valid_moves = self._get_valid_moves(board)

        if is_maximizing:
            value = -float("inf")
            for move in valid_moves:
                board.make_move(move)
                try:
                    score = self._alphabeta(
                        board=board,
                        depth=depth - 1,
                        alpha=alpha,
                        beta=beta,
                        is_maximizing=False,
                        ai_player=ai_player,
                    )
                finally:
                    board.undo_move(move)

                if score > value:
                    value = score
                if value > alpha:
                    alpha = value
                if beta <= alpha:
                    self.pruned_branches += 1
                    break
            return value

        else:
            value = float("inf")
            for move in valid_moves:
                board.make_move(move)
                try:
                    score = self._alphabeta(
                        board=board,
                        depth=depth - 1,
                        alpha=alpha,
                        beta=beta,
                        is_maximizing=True,
                        ai_player=ai_player,
                    )
                finally:
                    board.undo_move(move)

                if score < value:
                    value = score
                if value < beta:
                    beta = value
                if beta <= alpha:
                    self.pruned_branches += 1
                    break
            return value

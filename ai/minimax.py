

import time
from core.board import Board
from ai.heuristics import BoardEvaluator, WIN_SCORE, evaluate_board


class MinimaxSearch:
    def __init__(self, max_depth: int = 2, *, evaluator: BoardEvaluator = evaluate_board):
        if max_depth < 1:
            raise ValueError("max_depth must be at least 1")
        self.max_depth = max_depth
        self.evaluator = evaluator
        self.nodes_evaluated = 0
        self.last_search_time_ms = 0.0
        self.last_best_score = 0

    @staticmethod
    def _get_valid_moves(board: Board) -> list[int]:

        if board.is_game_over():
            return []
        return [i for i, val in enumerate(board.cells) if val == 0]

    def find_best_move(self, board: Board) -> int | None:
      
        start_time = time.perf_counter()
        self.nodes_evaluated = 0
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

        for move in valid_moves:
            board.make_move(move)
            try:
                score = self._minimax(
                    board=board,
                    depth=self.max_depth - 1,
                    is_maximizing=False,
                    ai_player=ai_player,
                )
            finally:
                board.undo_move(move)

            if score > best_score:
                best_score = score
                best_move = move

        self.last_best_score = int(best_score)
        self.last_search_time_ms = (time.perf_counter() - start_time) * 1000
        return best_move

    def _minimax(
        self,
        board: Board,
        depth: int,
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
        
            max_eval = -float("inf")
            for move in valid_moves:
                board.make_move(move)
                try:
                    eval_score = self._minimax(board, depth - 1, False, ai_player)
                finally:
                    board.undo_move(move)
                if eval_score > max_eval:
                    max_eval = eval_score
            return max_eval
        else:
            
            min_eval = float("inf")
            for move in valid_moves:
                board.make_move(move)
                try:
                    eval_score = self._minimax(board, depth - 1, True, ai_player)
                finally:
                    board.undo_move(move)
                if eval_score < min_eval:
                    min_eval = eval_score
            return min_eval

from core.lines import WINNING_LINES, LINES_PER_CELL


class Board:

    def __init__(self):
        self.cells = [0] * 64

        self.current_player = 1

        self.winner = 0

        self.move_count = 0

        self.move_history = []

    def make_move(self, index):

        if self.is_game_over():
            return False

        if index < 0 or index >= 64:
            return False

        if self.cells[index] != 0:
            return False

        self.cells[index] = self.current_player

        self.move_history.append(index)

        self.move_count += 1

        self.check_winner(index)

        self.current_player *= -1

        return True

    def undo_move(self, index):

        if not self.move_history:
            return False

        if self.move_history[-1] != index:
            return False

        player = self.cells[index]

        self.cells[index] = 0
        self.move_history.pop()

        self.move_count -= 1

        self.current_player = player

        self.winner = 0

        return True

    def check_winner(self, last_move):

        if last_move < 0 or last_move >= 64:
            return 0

        player = self.cells[last_move]

        if player == 0:
            return 0

        for line_id in LINES_PER_CELL[last_move]:

            line = WINNING_LINES[line_id]

            if all(self.cells[cell] == player for cell in line):
                self.winner = player
                return player

        return 0

    def is_draw(self):
        return self.move_count == 64 and self.winner == 0

    def is_game_over(self):
        return self.winner != 0 or self.is_draw()

    def render_ascii(self):

        symbols = {
            1: "X",
            -1: "O",
            0: "."
        }

        for z in range(4):

            print(f"\nLayer {z}:")

            for y in range(4):

                row = []

                for x in range(4):
                    index = z * 16 + y * 4 + x
                    row.append(symbols[self.cells[index]])

                print(" ".join(row))

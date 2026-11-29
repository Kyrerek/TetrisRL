import numpy as np


class HeuristicEvaulator:
    """Funkcja kosztu planszy dla afterstate'ów przygotowanych przez env.

    Wyszukiwanie legalnych lądowań wykonuje ``TetrisFullEnv``. Ta klasa nie
    symuluje ruchów ani grawitacji; ocenia tylko planszę po ustawieniu klocka.
    """

    def __init__(
        self,
        height_exp_base=1.15,
        height_weight=-1.0,
        bumpiness=-0.5,
        holes=-3.0,
        alive_reward=0.0,
        game_over_reward=-100.0,
    ):
        self.weights = {
            "height_exp_base": height_exp_base,
            "height_weight": height_weight,
            "bumpiness": bumpiness,
            "holes": holes,
            "alive_reward": alive_reward,
            "game_over_reward": game_over_reward,
        }
        self.line_rewards = {0: 0.0, 1: 1.0, 2: 3.0, 3: 5.0, 4: 8.0}

    def evaluate_board(
        self,
        board: np.ndarray,
        cleared_lines: int,
        game_over: bool = False,
    ) -> float:
        """Zwraca koszt afterstate'u przekazanego przez środowisko."""
        if game_over:
            return self.weights["game_over_reward"]

        rows, cols = board.shape
        has_block = board > 0
        col_heights = np.where(
            has_block.any(axis=0),
            rows - np.argmax(has_block, axis=0),
            0,
        )

        exp_height_sum = float(
            np.sum(self.weights["height_exp_base"] ** col_heights)
        )
        surface_bumpiness = float(np.sum(np.abs(np.diff(col_heights))))

        holes = 0
        for col in range(cols):
            height = col_heights[col]
            if height > 0:
                holes += int(np.sum(board[rows - height :, col] == 0))

        return (
            self.weights["alive_reward"]
            + self.weights["height_weight"] * exp_height_sum
            + self.weights["bumpiness"] * surface_bumpiness
            + self.weights["holes"] * holes
            + self.line_rewards[min(int(cleared_lines), 4)]
        )

    # Zachowanie pomocniczego API dla kodu, który korzystał z tej nazwy.
    def _heuristic_eval(self, board: np.ndarray, cleared_lines: int) -> float:
        return self.evaluate_board(board, cleared_lines)

import numpy as np

from .model import ModelProtocol
from evaulators import HeuristicEvaulator


class HeuristicModel(ModelProtocol):
    """Polityka wybierająca najlepszy afterstate przygotowany przez env.

    ``TetrisFullEnv`` wykonuje BFS i udostępnia legalne kandydaty przez
    ``cand_grid``, ``cand_vec`` oraz ``cand_mask``. Model nie generuje już
    własnej sekwencji ruchów klatkowych.
    """

    def __init__(self):
        self.eval = HeuristicEvaulator()

    def update(self, observation, reward, terminated, truncated, info):
        pass

    def predict(self, observation, env):
        """Wybiera indeks akcji z kandydatów wyliczonych przez środowisko."""
        grids = np.asarray(env.cand_grid)
        features = np.asarray(env.cand_vec)
        mask = np.asarray(env.cand_mask, dtype=bool)

        scores = np.full(len(grids), -np.inf, dtype=np.float64)
        for action, (grid, candidate_features) in enumerate(zip(grids, features)):
            if not mask[action]:
                continue

            cleared_lines = int(round(float(candidate_features[0]) * 4.0))
            game_over = bool(candidate_features[6] > 0.5)
            scores[action] = self.eval.evaluate_board(
                grid,
                cleared_lines,
                game_over=game_over,
            )

        if not np.any(mask):
            raise RuntimeError("TetrisFullEnv nie udostępnił żadnej legalnej akcji.")

        return int(np.argmax(scores))

from .model import ModelProtocol
from collections import deque
from evaulators import HeuristicEvaulator
import numpy as np
from common.actions import Actions

class HeuristicModel(ModelProtocol):
    def __init__(self):
        self.feature_moves = []
        self.curId = 0
        self._just_held = False
        self.eval = HeuristicEvaulator()

    def update(self,observation,reward,terminated,truncated,info):
        if terminated or truncated:
            self.feature_moves = []
            self.curId = 0
            self._just_held = False
        

    def predict(self,observation):
        if len(self.feature_moves) > self.curId:
            ret_move = self.feature_moves[self.curId]
            self.curId += 1
            return ret_move
        
        self.curId = 1
        self.feature_moves = self._calc_feature_moves(observation)
        return self.feature_moves[0]

    def _calc_feature_moves(self,obs):
        board = obs["board"]
        next_pieces = obs["next_pieces"]
        hold_piece = obs["hold_piece"]

        # Zachowujemy pełną macierz SRS i jej pozycję. Sam active_mask zawiera
        # tylko zajęte pola, więc odtworzenie kształtu od min/max przesuwa
        # pustą obwiednię I-tetromino i zmienia punkt obrotu.
        if "active_piece" in obs:
            height, width = (int(v) for v in obs["active_piece_size"])
            cur_box = obs["active_piece"][:height, :width].copy()
            start_r, start_c = (int(v) for v in obs["active_position"])
        else:
            parsed = self._extract_active_box(obs["active_mask"])
            if parsed is None:
                return [Actions.HARD_DROP]
            cur_box, start_r, start_c = parsed

        if not np.any(cur_box):
            return [Actions.HARD_DROP]
        next_box_1 = self._trim_4x4_to_srs_box(next_pieces[0])

        best_score, best_actions = self.eval.evaluate_branch(
            board=board,
            piece_a=cur_box,
            start_r=start_r,
            start_c=start_c,
            piece_b=next_box_1
        )
        used_hold = False

        # 2. Ocena wariantu z użyciem Hold (akcja 6), jeśli nie użyliśmy go tuż przed chwilą
        if not self._just_held:
            if np.any(hold_piece):
                swapped_a = self._trim_4x4_to_srs_box(hold_piece)
                swapped_b = next_box_1
            else:
                # Pusty schowek -> bieżący klocek trafia do Hold, a na planszę wchodzi next_pieces[0]
                swapped_a = next_box_1
                swapped_b = self._trim_4x4_to_srs_box(next_pieces[1])

            spawn_c = (board.shape[1]//2) - (swapped_a.shape[1] // 2)
            hold_score, hold_actions = self.eval.evaluate_branch(
                board=board,
                piece_a=swapped_a,
                start_r=1,
                start_c=spawn_c,
                piece_b=swapped_b
            )

            if hold_score > best_score:
                best_score = hold_score
                best_actions = [Actions.HOLD] + hold_actions
                used_hold = True

        self._just_held = used_hold
        return best_actions if best_actions else [Actions.HARD_DROP]


    @staticmethod
    def _trim_4x4_to_srs_box(mat_4x4: np.ndarray) -> np.ndarray:
        if np.any(mat_4x4[:, 3]) or np.any(mat_4x4[3, :]):
            return mat_4x4.copy()
        if np.any(mat_4x4[:, 2]) or np.any(mat_4x4[2, :]):
            return mat_4x4[:3, :3].copy()
        return mat_4x4[:2, :2].copy()

    @staticmethod
    def _extract_active_box(active_mask: np.ndarray):
        ys, xs = np.where(active_mask == 1)
        if len(ys) == 0:
            return None 
        
        rows, cols = active_mask.shape
        r_min, r_max = int(ys.min()), int(ys.max())
        c_min, c_max = int(xs.min()), int(xs.max())
        h = r_max - r_min + 1
        w = c_max - c_min + 1

        if h == 2 and w == 2:
            box_size = 2
        elif h == 4 or w == 4:
            box_size = 4
        else:
            box_size = 3

        r0 = min(r_min, rows - box_size)
        c0 = min(c_min, cols - box_size)
        box = active_mask[r0 : r0 + box_size, c0 : c0 + box_size].copy()
        return box, r0, c0
        

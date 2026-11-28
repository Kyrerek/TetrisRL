import gymnasium as gym
from gymnasium import spaces
import numpy as np
from functools import wraps


class HeuristicStepWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)

        self.rewards = {
            "game_over": -100.0,
            "cleared_lines": {
                1: 1.0,
                2: 3.0,
                3: 5.0,
                4: 10.0,
            },
            "holes": 0.1,
        }

        self.observation_space = spaces.Dict({
            "board": spaces.Box(low=0, high=1, shape=(20, 10), dtype=np.uint8),
            "active_mask": spaces.Box(low=0, high=1, shape=(20, 10), dtype=np.uint8),
            "active_piece": spaces.Box(low=0, high=1, shape=(4, 4), dtype=np.uint8),
            "active_piece_size": spaces.Box(low=2, high=4, shape=(2,), dtype=np.uint8),
            "active_position": spaces.Box(low=-20, high=20, shape=(2,), dtype=np.int32),
            "next_pieces": spaces.Box(low=0, high=1, shape=(4, 4, 4), dtype=np.uint8),
            "hold_piece": spaces.Box(low=0, high=1, shape=(4, 4), dtype=np.uint8),
        })

        self.current_holes_count = 0
        self._piece_placed = False
        self._hook_commit_method()

    def _hook_commit_method(self):
        original_commit = self.env.unwrapped.commit_active_tetromino

        @wraps(original_commit)
        def wrapped_commit(*args, **kwargs):
            self._piece_placed = True
            return original_commit(*args, **kwargs)

        self.env.unwrapped.commit_active_tetromino = wrapped_commit

    def reset(self, **kwargs):
        raw_obs, info = self.env.reset(**kwargs)
        self.current_holes_count = 0
        self._piece_placed = False
        clean_obs = self._process_obs(raw_obs)
        return clean_obs, info

    def step(self, action):
        raw_obs, original_reward, terminated, truncated, info = self.env.step(action)

        clean_obs = self._process_obs(raw_obs)

        removed_lines = info.get("lines_cleared", 0)
        piece_placed = self._piece_placed
        frame_reward = 0.0

        if terminated:
            frame_reward += self.rewards["game_over"]
        else:
            if self._piece_placed:
                n_holes = self._calc_holes(clean_obs["board"])
                if self.current_holes_count != n_holes:
                    frame_reward += (self.current_holes_count - n_holes) * abs(self.rewards["holes"])
                self._piece_placed = False
                self.current_holes_count = n_holes

            if removed_lines > 0:
                lines_max_4 = min(removed_lines, 4)
                frame_reward += self.rewards["cleared_lines"][lines_max_4]

        info = dict(info)
        info["piece_placed"] = piece_placed
        return clean_obs, frame_reward, terminated, truncated, info

    def _process_obs(self, raw_obs: dict) -> dict:
        """
        1. Wycięcie marginesów z jedynek (24x18 -> 20x10).
        2. Usunięcie spadającego klocka z planszy (zostaje sam ułożony stos).
        3. Przeniesienie dokładnie 4 komórek spadającego klocka na osobną maskę (20x10).
        4. Oddzielenie kolejki Next (4, 4, 4) oraz wyzerowanie pustego schowka Hold (4, 4).
        """
        # 1. Wycięcie właściwej planszy 20x10
        board = (raw_obs["board"][:20, 4:14] > 0).astype(np.uint8)
        active_mask = np.zeros((20, 10), dtype=np.uint8)
        tetromino = self.env.unwrapped.active_tetromino
        x = int(self.env.unwrapped.x) - 4 
        y = int(self.env.unwrapped.y)
        piece = (tetromino.matrix > 0).astype(np.uint8)
        height, width = piece.shape
        active_piece = np.zeros((4, 4), dtype=np.uint8)
        active_piece[:height, :width] = piece
        y_start = max(y, 0)
        y_end = min(20, y + height)
        x_start = max(x, 0)
        x_end = min(10, x + width)
        if y_start < y_end and x_start < x_end:
            active_mask[y_start:y_end, x_start:x_end] = piece[
                y_start - y : y_end - y,
                x_start - x : x_end - x,
            ]
        board = np.clip(
            board.astype(np.int8) - active_mask.astype(np.int8),
            0,
            1,
        ).astype(np.uint8)

        queue_bin = (raw_obs["queue"] > 0).astype(np.uint8)
        next_pieces = np.stack(
            [queue_bin[:, i : i + 4] for i in range(0, queue_bin.shape[1], 4)],
            axis=0,
        )

        holder_raw = raw_obs["holder"]
        if np.all(holder_raw == 1):
            hold_piece = np.zeros((4, 4), dtype=np.uint8)
        else:
            hold_piece = (holder_raw > 0).astype(np.uint8)

        return {
            "board": board,
            "active_mask": active_mask,
            "active_piece": active_piece,
            "active_piece_size": np.array([height, width], dtype=np.uint8),
            "active_position": np.array([y, x], dtype=np.int32),
            "next_pieces": next_pieces,
            "hold_piece": hold_piece,
        }

    def _calc_holes(self, clean_board: np.ndarray) -> int:
        padded = np.pad(clean_board, ((1, 0), (0, 0)), mode="constant", constant_values=0)
        rows, cols = padded.shape

        visited = {(0, 0)}
        stack = [(0, 0)]

        while stack:
            r, c = stack.pop()
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and padded[nr, nc] == 0 and (nr, nc) not in visited:
                    visited.add((nr, nc))
                    stack.append((nr, nc))

        zero_count = int(np.sum(padded == 0))
        return zero_count - len(visited)

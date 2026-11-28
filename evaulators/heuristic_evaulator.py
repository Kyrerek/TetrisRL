import numpy as np
from collections import deque
from common.actions import Actions

class HeuristicEvaulator:
    def __init__(self,
        height_exp_base = 1.15,
        height_weight = -1.0,
        bumpiness = -0.65,
        holes = -0.5,
        alive_reward = 0.0,
        game_over_reward = -100.0,
    ):
        self.weights = {
            "height_exp_base": height_exp_base,   # wykładnicza kara za wysokość kolumn (b^h)
            "height_weight": height_weight,     # waga sumy wykładniczych wysokości
            "bumpiness": bumpiness,        # kara za różnice wysokości sąsiednich kolumn
            "holes": holes,              
            "alive_reward": alive_reward, 
            "game_over_reward": game_over_reward,
        }
        
        self.line_rewards = {0: 0.0, 1: 1.0, 2: 3.0, 3: 5.0, 4: 8.0}

    def evaluate_branch(self, board: np.ndarray, piece_a: np.ndarray, start_r: int, start_c: int, piece_b):
        """Uruchamia BFS dla klocka A, a dla jego pozycji końcowych sprawdza klocek B (lookahead)."""
        landings_a = self._bfs_landings(board, piece_a, start_r, start_c)
        if not landings_a:
            return -float("inf"), [Actions.HARD_DROP]

        best_score = -float("inf")
        best_actions = [Actions.HARD_DROP]

        for board_after_a, lines_a, actions_a in landings_a:
            if piece_b is None:
                score = self._heuristic_eval(board_after_a, lines_a)
                if score > best_score:
                    best_score = score
                    best_actions = actions_a
            else:
                spawn_c_b = (board_after_a.shape[1]//2) - (piece_b.shape[1] // 2)
                landings_b = self._bfs_landings(board_after_a, piece_b, 0, spawn_c_b)

                if not landings_b:
                    # Brak legalnego lądowania następnego klocka odpowiada
                    # przegranej w środowisku DQN.
                    score = self._heuristic_eval(board_after_a, lines_a)
                    score += self.weights["game_over_reward"]
                    if score > best_score:
                        best_score = score
                        best_actions = actions_a
                else:
                    for board_after_b, lines_b, _ in landings_b:
                        score = self._heuristic_eval(board_after_b, lines_a + lines_b)
                        if score > best_score:
                            best_score = score
                            best_actions = actions_a

        return best_score, best_actions

    def _bfs_landings(
        self,
        board: np.ndarray,
        piece_box: np.ndarray,
        start_r: int,
        start_c: int,
    ):
        """BFS zgodny z TetrisGymnasium przy włączonej grawitacji.

        Każda akcja poza HARD_DROP najpierw zmienia pozycję/orientację,
        a następnie automatycznie przesuwa klocek o jeden wiersz. Jeśli ten
        drugi ruch jest niemożliwy, środowisko od razu blokuje klocek.
        """
        rotations = self._get_rotations(piece_box)
        if not self._is_valid(board, rotations[0], start_r, start_c):
            return []

        q = deque([(start_r, start_c, 0, [])])
        visited = {(start_r, start_c, 0)}
        landing_paths: dict[tuple[int, int, int], list[int]] = {}

        def add_landing(r, c, rot, actions):
            key = (r, c, rot)
            if key not in landing_paths or len(actions) < len(landing_paths[key]):
                landing_paths[key] = actions

        while q:
            r, c, rot, path = q.popleft()
            cells = rotations[rot]

            # HARD_DROP blokuje klocek natychmiast na najniższej pozycji.
            drop_r = r
            while self._is_valid(board, cells, drop_r + 1, c):
                drop_r += 1
            add_landing(drop_r, c, rot, path + [Actions.HARD_DROP])

            # Ruch poziomy i obrót są wykonywane przed automatycznym spadkiem.
            transitions = (
                (Actions.LEFT, r, c - 1, rot),
                (Actions.RIGHT, r, c + 1, rot),
                (Actions.ROTATE_CW, r, c, (rot + 1) % 4),
                (Actions.ROTATE_CCW, r, c, (rot - 1) % 4),
            )
            for action, nr, nc, nrot in transitions:
                if not self._is_valid(board, rotations[nrot], nr, nc):
                    continue

                if self._is_valid(board, rotations[nrot], nr + 1, nc):
                    state = (nr + 1, nc, nrot)
                    if state not in visited:
                        visited.add(state)
                        q.append((nr + 1, nc, nrot, path + [action]))
                else:
                    add_landing(nr, nc, nrot, path + [action])

            # SOFT_DROP przesuwa ręcznie o jeden wiersz, po czym grawitacja
            # wykonuje drugi krok. Jeśli pierwszy krok jest niemożliwy,
            # środowisko blokuje klocek na bieżącej pozycji.
            if self._is_valid(board, cells, r + 1, c):
                nr = r + 1
                if self._is_valid(board, cells, nr + 1, c):
                    state = (nr + 1, c, rot)
                    if state not in visited:
                        visited.add(state)
                        q.append((nr + 1, c, rot, path + [Actions.SOFT_DROP]))
                else:
                    add_landing(nr, c, rot, path + [Actions.SOFT_DROP])
            else:
                add_landing(r, c, rot, path + [Actions.SOFT_DROP])

        results = []
        seen_boards = set()
        for (lr, lc, lrot), actions in landing_paths.items():
            new_board, cleared = self._place_and_clear(board, rotations[lrot], lr, lc)
            board_bytes = new_board.tobytes()
            if board_bytes not in seen_boards:
                seen_boards.add(board_bytes)
                results.append((new_board, cleared, actions))
        return results


    
    def _heuristic_eval(self, board: np.ndarray, cleared_lines: int) -> float:
        """
        Funkcja oceny oparta na wysokościach kolumn (Bergmark, 2015):
        wykładnicza kara za wysokość + nierówność powierzchni + dziury + bonus za linie.
        """
        rows,cols = board.shape
        # Wyznaczenie wysokości każdej z 10 kolumn
        has_block = board > 0
        col_heights = np.where(has_block.any(axis=0), rows - np.argmax(has_block, axis=0), 0)

        # 1. Wykładnicza funkcja wagowa wysokości (główna idea pracy Bergmarka)
        exp_height_sum = float(np.sum(self.weights["height_exp_base"] ** col_heights))

        # 2. Nierówność powierzchni (suma różnic sąsiednich kolumn)
        bumpiness = float(np.sum(np.abs(np.diff(col_heights))))

        # 3. Liczba dziur (puste komórki poniżej najwyższego klocka w danej kolumnie)
        holes = 0
        for c in range(cols):
            h = col_heights[c]
            if h > 0:
                holes += int(np.sum(board[rows - h :, c] == 0))

        return (
            self.weights["alive_reward"]
            + self.weights["height_weight"] * exp_height_sum
            + self.weights["bumpiness"] * bumpiness
            + self.weights["holes"] * holes
            + self.line_rewards[min(cleared_lines, 4)]
        )


    @staticmethod
    def _place_and_clear(board: np.ndarray, cells: tuple[tuple[int, int], ...], r: int, c: int):
        new_board = board.copy()
        for dr, dc in cells:
            new_board[r + dr, c + dc] = 1

        full_rows = np.all(new_board == 1, axis=1)
        cleared = int(np.sum(full_rows))
        if cleared > 0:
            remaining = new_board[~full_rows]
            new_board = np.vstack([np.zeros((cleared, board.shape[1]), dtype=np.uint8), remaining])

        return new_board, cleared


    @staticmethod
    def _get_rotations(piece_box: np.ndarray) -> list[tuple[tuple[int, int], ...]]:
        rots = []
        for k in range(4):
            # Kolejność orientacji musi odpowiadać rotate() w środowisku:
            # CW = np.rot90(..., k=1), CCW = np.rot90(..., k=-1).
            rotated = np.rot90(piece_box, k)
            ys, xs = np.where(rotated == 1)
            rots.append(tuple(sorted(zip(ys.tolist(), xs.tolist()))))
        return rots

    @staticmethod
    def _is_valid(board: np.ndarray, cells: tuple[tuple[int, int], ...], r: int, c: int) -> bool:
        rows,cols = board.shape
        for dr, dc in cells:
            nr, nc = r + dr, c + dc
            if nr < 0 or nr >= rows or nc < 0 or nc >= cols or board[nr, nc] != 0:
                return False
        return True

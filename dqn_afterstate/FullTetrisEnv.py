"""Tetris z pelnymi zasadami (grawitacja, swap, ruch po planszy) i decyzjami
na poziomie ustawienia klocka.

Agent wybiera CEL: (swap?, kolumna, rotacja). Srodowisko:
  1. planuje (BFS po klatkach, z grawitacja 1 wiersz/klatke, kolizjami, ruchem
     w bok i obrotami) czy i jak klocek moze fizycznie tam dotrzec,
  2. dopuszcza tylko ustawienia osiagalne (w tym wsuniecia pod nawisy),
  3. odgrywa znaleziona sekwencje akcji KLATKA PO KLATCE w oryginalnym
     silniku Tetris Gymnasium (mozna ja animowac przez frame_callback).

Akcje: use_swap=True -> Discrete(2*width*4): a = swap*(width*4) + kolumna*4 + rotacja,
       kolumna = lewa skrajna zajeta kolumna klocka. Akcja nieosiagalna jest
       zamieniana na najblizsza osiagalna (ta sama rotacja), a swap przy
       niedostepnym swapie na ustawienie bez swapu.
Obserwacja: plaski wektor float32 w [0,1]:
  [cechy planszy PO ustawieniu dla kazdej akcji (7 cech)] + klocek aktualny,
  trzymany, nastepny (one-hot) + swap_dostepny + wysokosci kolumn.
"""
import collections

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from tetris_gymnasium.envs.tetris import Tetris  # noqa: F401

LINE_REWARD = {0: 0.0, 1: 1.0, 2: 3.0, 3: 5.0, 4: 8.0}
N_FEATS = 7  # lines, holes, bumpiness, aggregate height, max height, legal, dead


def board_stats(g):
    """g: bool (H, W) -> (holes, bumpiness, aggregate_height, max_height, heights)."""
    h = g.shape[0]
    any_ = g.any(axis=0)
    first = g.argmax(axis=0)
    heights = np.where(any_, h - first, 0)
    holes = int((heights - g.sum(axis=0)).sum())
    bump = int(np.abs(np.diff(heights)).sum())
    return holes, bump, int(heights.sum()), int(heights.max()), heights


class TetrisFullEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self, width=10, height=20, use_swap=True, w_holes=0.3, alive=0.1,
                 game_over=-2.0, render_mode=None, frame_callback=None):
        super().__init__()
        self.env = gym.make("tetris_gymnasium/Tetris", width=width, height=height,
                            render_mode=render_mode)
        self.base = b = self.env.unwrapped
        self.render_mode = render_mode
        self.frame_callback = frame_callback
        self.use_swap = use_swap
        self.W, self.H, self.P, self.WP = width, height, b.padding, b.width_padded
        self.nb = len(b.base_pixels)
        self.n_pieces = len(b.tetrominoes)
        self.w_holes, self.alive, self.r_game_over = w_holes, alive, game_over
        self.act = b.actions
        self._pow2 = (1 << np.arange(self.WP)).astype(np.int64)

        # rotacje: [klocek][r] -> macierz bool, maski wierszy, lewa zajeta kolumna
        self.rot_mat, self.rot_rows, self.rot_left = [], [], []
        for t in b.tetrominoes:
            mats, cur = [], t
            for _ in range(4):
                mats.append(cur.matrix > 0)
                cur = b.rotate(cur)
            self.rot_mat.append(mats)
            self.rot_rows.append([[int(sum(1 << j for j in range(m.shape[1]) if m[i, j]))
                                   for i in range(m.shape[0])] for m in mats])
            self.rot_left.append([int(np.flatnonzero(m.any(axis=0))[0]) for m in mats])

        self.n_branch = 2 if use_swap else 1
        self.per_branch = width * 4
        self.n_actions = self.n_branch * self.per_branch
        self.action_space = spaces.Discrete(self.n_actions)
        dim = self.n_actions * N_FEATS + 3 * self.n_pieces + 1 + width
        self.observation_space = spaces.Box(0.0, 1.0, (dim,), np.float32)
        self.action_mask = np.ones(self.n_actions, dtype=bool)
        self._plans = [{}, {}]
        self._target = []
        self.last_pred = None

    # ------------------------------------------------------------------ pomocnicze
    def _locked(self):
        return self.base.board[: self.H, self.P: self.P + self.W] >= 2

    def _piece_index(self, t):
        return int(t.id - self.nb)

    def _rows(self):
        occ = (self.base.board != 0).astype(np.int64)
        return (occ * self._pow2).sum(axis=1).tolist()

    def _bfs(self, rows, piece, start, first_actions):
        """BFS po stanach (x, y, r) miedzy klatkami. Zwraca {(kolumna, r): plan}."""
        pm, P, A = self.rot_rows[piece], self.P, self.act
        cache = {}

        def free(x, y, r):
            k = (x, y, r)
            v = cache.get(k)
            if v is None:
                v = True
                for i, m in enumerate(pm[r]):
                    if m and rows[y + i] & (m << x):
                        v = False
                        break
                cache[k] = v
            return v

        moves = ((A.move_left, -1, 0, 0), (A.move_right, 1, 0, 0), (A.move_down, 0, 1, 0),
                 (A.rotate_clockwise, 0, 0, 1), (A.rotate_counterclockwise, 0, 0, -1),
                 (A.no_op, 0, 0, 0))
        parent = {start: None}
        queue = collections.deque([start])
        locks = {}
        while queue:
            s = queue.popleft()
            x, y, r = s
            for act, dx, dy, dr in moves:
                nx, ny, nr = x + dx, y + dy, (r + dr) % 4
                if (dx or dy or dr) and not free(nx, ny, nr):
                    nx, ny, nr = x, y, r          # ruch zablokowany: klocek zostaje
                if free(nx, ny + 1, nr):          # grawitacja
                    ns = (nx, ny + 1, nr)
                    if ns not in parent:
                        parent[ns] = (s, act)
                        queue.append(ns)
                else:                              # blokada klocka w (nx, ny, nr)
                    key = (nx - P + self.rot_left[piece][nr], nr)
                    cur = locks.get(key)
                    if cur is None or ny > cur[0]:
                        locks[key] = (ny, s, act, (nx, ny, nr))
        plans = {}
        for key, (ny, s, act, pos) in locks.items():
            path = [act]
            while parent[s] is not None:
                s, a = parent[s]
                path.append(a)
            path.reverse()
            plans[key] = {"path": list(first_actions) + path, "pos": pos, "piece": piece}
        return plans

    def _afterstate(self, locked, plan):
        x, y, r = plan["pos"]
        ri, ci = np.nonzero(self.rot_mat[plan["piece"]][r])
        g = locked.copy()
        g[y + ri, x - self.P + ci] = True
        full = g.all(axis=1)
        lines = int(full.sum())
        if lines:
            g = np.vstack([np.zeros((lines, self.W), bool), g[~full]])
        plan["grid"], plan["lines"] = g, lines
        holes, bump, agg, mx, heights = board_stats(g)
        plan["heights"] = (heights / self.H).astype(np.float32)
        area = self.W * self.H
        return (lines / 4.0, min(holes / 20.0, 1.0), min(bump / 50.0, 1.0),
                agg / area, mx / self.H, 1.0, 0.0)

    def _plan_all(self):
        b = self.base
        rows, locked = self._rows(), self._locked()
        cur_piece = self._piece_index(b.active_tetromino)
        self._plans = [{}, {}]
        self._plans[0] = self._bfs(rows, cur_piece, (b.x, b.y, 0), [])

        held = b.holder.get_tetrominoes()
        self.swap_available = bool(self.use_swap and not b.has_swapped)
        if self.swap_available:
            q = b.queue.get_queue()
            piece = self._piece_index(held[0]) if held else int(q[0])
            x_sp = self.WP // 2 - self.rot_mat[piece][0].shape[0] // 2
            pm = self.rot_rows[piece][0]

            def free(x, y):
                return not any(m and rows[y + i] & (m << x) for i, m in enumerate(pm))

            sw = [self.act.swap]
            if not free(x_sp, 0) or not free(x_sp, 1):
                # swap konczy sie blokada / porazka juz w pierwszej klatce
                key = (x_sp - self.P + self.rot_left[piece][0], 0)
                self._plans[1] = {key: {"path": sw, "pos": (x_sp, 0, 0), "piece": piece,
                                        "dead": not free(x_sp, 0)}}
            else:
                self._plans[1] = self._bfs(rows, piece, (x_sp, 1, 0), sw)

        # cechy i mapowanie akcji
        feats = np.zeros((self.n_actions, N_FEATS), np.float32)
        plan_feats = [{}, {}]
        for br in range(self.n_branch):
            for key, plan in self._plans[br].items():
                if plan.get("dead"):
                    plan_feats[br][key] = np.array([0, 0, 0, 0, 0, 1, 1], np.float32)
                    plan["grid"], plan["lines"] = locked, 0
                    plan["heights"] = np.zeros(self.W, np.float32)
                else:
                    plan_feats[br][key] = np.array(self._afterstate(locked, plan), np.float32)
        self._target = []
        mask = np.zeros(self.n_actions, bool)
        for a in range(self.n_actions):
            br, rest = divmod(a, self.per_branch)
            orig_br = br
            col, r = divmod(rest, 4)
            if br == 1 and not self._plans[1]:
                br = 0
            keys = self._plans[br]
            if (col, r) in keys:
                mask[a] = orig_br == br
                tgt = (col, r)
            else:
                same_r = [k for k in keys if k[1] == r]
                pool = same_r if same_r else list(keys)
                tgt = min(pool, key=lambda k: (abs(k[0] - col), abs(k[1] - r)))
            self._target.append((br, tgt))
            feats[a] = plan_feats[br][tgt]
        self.action_mask = mask
        self._build_candidates(feats_by_plan=plan_feats)
        return feats

    CAND_DIM = 6 + 10 + 1 + 7 + 7  # (zalezy od width=10 i 7 klockow)

    def _build_candidates(self, feats_by_plan):
        """Dla kazdej akcji: wektor cech i plansza PO ustawieniu (dla V(afterstate))."""
        b = self.base
        q = [int(v) for v in b.queue.get_queue()]
        held = b.holder.get_tetrominoes()
        cur_idx = self._piece_index(b.active_tetromino)
        hold_cur = self._piece_index(held[0]) if held else -1
        n = self.n_pieces

        def onehot(i):
            v = np.zeros(n, np.float32)
            if i >= 0:
                v[i] = 1.0
            return v

        cache = {}
        vecs = np.zeros((self.n_actions, 6 + self.W + 1 + 2 * n), np.float32)
        grids = np.zeros((self.n_actions, self.H, self.W), np.float32)
        for a, (br, key) in enumerate(self._target):
            if (br, key) not in cache:
                plan, f = self._plans[br][key], feats_by_plan[br][key]
                if br == 0:
                    hold_after, next_after = hold_cur, q[0]
                else:
                    hold_after = cur_idx
                    next_after = q[0] if held else q[min(1, len(q) - 1)]
                vec = np.concatenate([f[[0, 1, 2, 3, 4, 6]], plan["heights"], [float(br)],
                                      onehot(hold_after), onehot(next_after)]).astype(np.float32)
                cache[(br, key)] = (vec, plan["grid"].astype(np.float32))
            vecs[a], grids[a] = cache[(br, key)]
        self.cand_vec, self.cand_grid, self.cand_mask = vecs, grids, self.action_mask.copy()

    def _obs(self):
        b = self.base
        feats = self._plan_all()
        cur = np.zeros(self.n_pieces, np.float32)
        cur[self._piece_index(b.active_tetromino)] = 1.0
        hold = np.zeros(self.n_pieces, np.float32)
        held = b.holder.get_tetrominoes()
        if held:
            hold[self._piece_index(held[0])] = 1.0
        nxt = np.zeros(self.n_pieces, np.float32)
        q = b.queue.get_queue()
        if len(q):
            nxt[int(q[0])] = 1.0
        heights = board_stats(self._locked())[4] / self.H
        return np.concatenate([feats.ravel(), cur, hold, nxt,
                               [float(self.swap_available)], heights]).astype(np.float32)

    # ------------------------------------------------------------------ API gymnasium
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        engine_seed = None
        if seed is not None:
            # 1) silnik traktuje seed=0 jak brak seeda -> przesuwam o 1,
            # 2) silnik tasuje "worek" klockow W MIEJSCU, wiec kolejnosc klockow zalezala od
            #    poprzednich gier w tej samej instancji -> przed seedowaniem przywracam
            #    worek do stanu poczatkowego. Dzieki temu seed jednoznacznie okresla klocki.
            engine_seed = int(seed) + 1
            rnd = self.base.randomizer
            rnd.bag = np.arange(rnd.size, dtype=np.int8)
            rnd.index = 0
        self.env.reset(seed=engine_seed)
        return self._obs(), {"action_mask": self.action_mask.copy()}

    def step(self, action):
        a = int(action)
        br, key = self._target[a]
        plan = self._plans[br][key]
        self.last_pred = plan["grid"]
        was_remapped = not self.action_mask[a]
        holes_before = board_stats(self._locked())[0]
        terminated, lines = False, 0
        for act in plan["path"]:
            _, _, term, _, info = self.base.step(int(act))
            if self.frame_callback is not None:
                self.frame_callback()
            lines = int(info.get("lines_cleared", 0))
            terminated = bool(term)
        if terminated:
            return (np.zeros(self.observation_space.shape, np.float32), self.r_game_over, True,
                    False, {"lines_cleared": lines, "remapped": was_remapped,
                            "frames": len(plan["path"]), "swapped": br == 1,
                            "reward_parts": {"game_over": self.r_game_over}})
        holes_after = board_stats(self._locked())[0]
        parts = {"alive": self.alive, "lines": LINE_REWARD[min(lines, 4)],
                 "holes": -self.w_holes * (holes_after - holes_before)}
        reward = sum(parts.values())
        obs = self._obs()
        return obs, float(reward), False, False, {
            "reward_parts": parts,
            "lines_cleared": lines, "holes": holes_after, "remapped": was_remapped,
            "frames": len(plan["path"]), "swapped": br == 1,
            "action_mask": self.action_mask.copy()}

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()
"""Wrapper zbierajacy statystyki gry i (w trybie human) rysujacy je obok planszy.

Nie zmienia zachowania srodowiska - tylko liczy: punkty, linie, klocki, sume nagrod
(osobno dodatnie i ujemne), czas gry i liczbe klatek. Uzycie:

    env = GameStatsWrapper(TetrisFullEnv(render_mode="rgb_array"), human=True, fps=30)
    obs, info = env.reset(seed=42)
    ...
    print(env.get_stats())

Bez human=True nic nie jest rysowane (statystyki sa liczone dalej, np. do ewaluacji).
Punkty liczone jak w silniku Tetris Gymnasium: linie^2 * szerokosc (10/40/90/160).
"""
import time

import gymnasium as gym


class GameStatsWrapper(gym.Wrapper):
    def __init__(self, env, human=False, fps=30, scale=2, panel_width=300):
        super().__init__(env)
        self.human, self.fps, self.scale, self.panel_width = human, fps, scale, panel_width
        self._pg = self._screen = self._clock = self._font = self._font_big = None
        self._frame = None
        self._finished = False
        self._reset_stats()
        if human:
            import pygame
            self._pg = pygame
            if getattr(env.unwrapped, "render_mode", None) != "rgb_array":
                raise ValueError('human=True wymaga TetrisFullEnv(render_mode="rgb_array")')
            env.unwrapped.frame_callback = self._on_frame

    # przekazuje np. cand_vec, cand_grid, cand_mask, H, W, n_actions do srodowiska
    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self.env, name)

    # ------------------------------------------------------------------ statystyki
    def _reset_stats(self):
        self.points = self.lines = self.pieces = self.swaps = self.game_frames = 0
        self.reward_pos = self.reward_neg = 0.0
        self.parts = {}
        self._t0 = time.perf_counter()
        self._t_end = None
        self._finished = False

    def get_stats(self):
        elapsed = (self._t_end or time.perf_counter()) - self._t0
        return {
            "points": self.points, "lines": self.lines, "pieces": self.pieces,
            "swaps": self.swaps, "game_frames": self.game_frames,
            "reward_total": self.reward_pos + self.reward_neg,
            "reward_positive": self.reward_pos, "reward_negative": self.reward_neg,
            "reward_parts": dict(self.parts), "elapsed_s": elapsed,
        }

    def reset(self, **kwargs):
        self._reset_stats()
        out = self.env.reset(**kwargs)
        if self.human:
            self._on_frame(wait=False)
        return out

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        lines = int(info.get("lines_cleared", 0))
        self.pieces += 1
        self.lines += lines
        self.points += lines * lines * self.env.unwrapped.W
        self.swaps += int(bool(info.get("swapped", False)))
        self.game_frames += int(info.get("frames", 0))
        for k, v in info.get("reward_parts", {"total": reward}).items():
            self.parts[k] = self.parts.get(k, 0.0) + v
            if v > 0:
                self.reward_pos += v
            else:
                self.reward_neg += v
        if term or trunc:
            self._t_end = time.perf_counter()
            self._finished = True
        info = dict(info, stats=self.get_stats())
        if self.human and (term or trunc):
            self._on_frame(wait=False)
        return obs, reward, term, trunc, info

    # ------------------------------------------------------------------ rysowanie
    def _init_window(self, frame):
        pg = self._pg
        pg.init()
        pg.font.init()
        h, w = frame.shape[:2]
        self._size = (w * self.scale, h * self.scale)
        self._screen = pg.display.set_mode((self._size[0] + self.panel_width, self._size[1]))
        pg.display.set_caption("Tetris DQN")
        self._clock = pg.time.Clock()
        try:
            self._font = pg.font.SysFont("menlo,consolas,dejavusansmono,monospace", 20)
            self._font_big = pg.font.SysFont("menlo,consolas,dejavusansmono,monospace", 26, bold=True)
        except Exception:
            self._font, self._font_big = pg.font.Font(None, 24), pg.font.Font(None, 32)

    def _draw(self):
        pg, scr = self._pg, self._screen
        scr.fill((18, 18, 24))
        surf = pg.surfarray.make_surface(self._frame.swapaxes(0, 1))
        scr.blit(pg.transform.scale(surf, self._size), (0, 0))
        s = self.get_stats()
        x, y = self._size[0] + 18, 14
        white, green, red, grey = (235, 235, 235), (110, 220, 130), (240, 110, 110), (150, 150, 160)
        m, sec = divmod(int(s["elapsed_s"]), 60)
        rows = [
            ("Punkty", f"{s['points']}", white, True),
            ("Linie", f"{s['lines']}", white, False),
            ("Klocki", f"{s['pieces']}", white, False),
            ("Swapy", f"{s['swaps']}", white, False),
            None,
            ("Nagroda", f"{s['reward_total']:+.1f}", white, True),
            ("  dodatnia", f"{s['reward_positive']:+.1f}", green, False),
            ("  ujemna", f"{s['reward_negative']:+.1f}", red, False),
            None,
            ("Czas", f"{m:02d}:{sec:02d}", white, False),
            ("Klatki gry", f"{s['game_frames']}", white, False),
        ]
        for row in rows:
            if row is None:
                y += 12
                continue
            label, value, color, big = row
            font = self._font_big if big else self._font
            scr.blit(font.render(label, True, grey), (x, y))
            v = font.render(value, True, color)
            scr.blit(v, (self._size[0] + self.panel_width - 18 - v.get_width(), y))
            y += font.get_height() + 6
        if self._finished:
            msg = self._font_big.render("KONIEC GRY", True, red)
            scr.blit(msg, (x, self._size[1] - msg.get_height() - 16))
        pg.display.flip()

    def _on_frame(self, wait=True):
        pg = self._pg
        frame = self.env.render()
        if frame is None:
            return
        self._frame = frame
        if self._screen is None:
            self._init_window(frame)
        for e in pg.event.get():
            if e.type == pg.QUIT:
                self.close()
                raise SystemExit
        self._draw()
        if wait:
            self._clock.tick(self.fps)

    def hold(self, seconds=None):
        """Zostawia ostatni obraz na ekranie (seconds=None: do zamkniecia okna)."""
        if not self.human or self._screen is None:
            return
        pg, t_end = self._pg, (time.perf_counter() + seconds if seconds else None)
        self._draw()
        while t_end is None or time.perf_counter() < t_end:
            for e in pg.event.get():
                if e.type in (pg.QUIT, pg.KEYDOWN):
                    return
            self._clock.tick(30)

    def close(self):
        if self.human and self._pg is not None:
            self._pg.display.quit()
            self._screen = None
        self.env.close()

"""Ewaluacja ze statystykami (bez torcha, wiec mozna testowac dowolna polityke)."""
import csv

import numpy as np

from .FullTetrisEnv import TetrisFullEnv
from .GameStatsWrapper import GameStatsWrapper

COLS = ["seed", "result", "lines", "points", "pieces", "swaps", "reward_total",
        "reward_positive", "reward_negative", "game_frames", "elapsed_s",
        "r_alive", "r_lines", "r_holes", "r_game_over"]


def evaluate_policy(choose, n_seeds=50, cap=1000, csv_path=None):
    """choose(env) -> indeks akcji (0..79). Zwraca liste wierszy ze statystykami."""
    env = GameStatsWrapper(TetrisFullEnv())
    rows = []
    for seed in range(n_seeds):
        env.reset(seed=seed)
        done = False
        while not done and env.get_stats()["pieces"] < cap:
            _, _, term, trunc, _ = env.step(choose(env))
            done = term or trunc
        s = env.get_stats()
        parts = s.pop("reward_parts")
        row = dict(s, seed=seed, result="przegrana" if done else "limit",
                   r_alive=parts.get("alive", 0.0), r_lines=parts.get("lines", 0.0),
                   r_holes=parts.get("holes", 0.0), r_game_over=parts.get("game_over", 0.0))
        rows.append(row)
        print(f"Seed {seed:02d} | {row['result']:9s} | lines {row['lines']:4d} | points {row['points']:6d} "
              f"| pieces {row['pieces']:5d} | swaps {row['swaps']:4d} | reward {row['reward_total']:+8.1f} "
              f"(+{row['reward_positive']:.1f} / {row['reward_negative']:.1f}) "
              f"| frames {row['game_frames']:6d} | {row['elapsed_s']:.1f}s")
    env.close()

    def m(key):
        v = np.array([r[key] for r in rows], dtype=float)
        return f"{v.mean():.1f} (std {v.std():.1f}, min {v.min():.0f}, max {v.max():.0f})"

    lost = sum(r["result"] == "przegrana" for r in rows)
    print("\n========== PODSUMOWANIE ==========")
    print(f"Epizody: {n_seeds} | limit klockow: {cap} | przegranych: {lost}/{n_seeds}")
    for label, key in [("Linie", "lines"), ("Punkty", "points"), ("Klocki", "pieces"),
                       ("Swapy", "swaps"), ("Nagroda suma", "reward_total"),
                       ("  dodatnia", "reward_positive"), ("  ujemna", "reward_negative"),
                       ("Klatki gry", "game_frames"), ("Czas [s]", "elapsed_s")]:
        print(f"{label:14s} {m(key)}")
    print("Skladniki nagrody (srednio na epizod): "
          + ", ".join(f"{k[2:]} {np.mean([r[k] for r in rows]):+.1f}"
                      for k in ("r_alive", "r_lines", "r_holes", "r_game_over")))
    tot_p = sum(r["pieces"] for r in rows)
    print(f"Linie na klocek: {sum(r['lines'] for r in rows) / tot_p:.3f} (maksimum ok. 0.4) | "
          f"klatek na klocek: {sum(r['game_frames'] for r in rows) / tot_p:.1f}")
    if csv_path:
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print("Wyniki zapisano do:", csv_path)
    return rows

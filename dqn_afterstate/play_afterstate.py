"""Podglad gry: klocek spada z grawitacja, agent przesuwa/obraca/swapuje go klatka po klatce.
Obok planszy: punkty, linie, klocki, suma nagrod (dodatnie/ujemne), czas.

    uv run play_afterstate.py model/dqn/afterstate_mlp.pt [max_klockow] [fps]
"""
import sys

import torch

from FullTetrisEnv import TetrisFullEnv
from GameStatsWrapper import GameStatsWrapper
from afterstate_net import make_model

PATH = sys.argv[1] if len(sys.argv) > 1 else "model/dqn/afterstate_mlp.pt"
MAX_PIECES = int(sys.argv[2]) if len(sys.argv) > 2 else 500
FPS = int(sys.argv[3]) if len(sys.argv) > 3 else 30

if __name__ == "__main__":
    env = GameStatsWrapper(TetrisFullEnv(render_mode="rgb_array"), human=True, fps=FPS)
    ck = torch.load(PATH, map_location="cpu")
    net = make_model(ck["arch"], ck["d_vec"], env.H, env.W)
    net.load_state_dict(ck["state_dict"])
    net.eval()
    use_grid = ck["arch"] == "cnn"

    env.reset(seed=42)
    done = False
    while not done and env.get_stats()["pieces"] < MAX_PIECES:
        with torch.no_grad():
            v = net(torch.as_tensor(env.cand_vec), torch.as_tensor(env.cand_grid) if use_grid else None)
            v = v.masked_fill(~torch.as_tensor(env.cand_mask), -1e9)
        _, _, term, trunc, info = env.step(int(v.argmax()))
        done = term or trunc
    stats = env.get_stats()
    print("Przegrana" if done else f"Limit {MAX_PIECES} klockow", "|", stats)
    env.hold(seconds=5)
    env.close()
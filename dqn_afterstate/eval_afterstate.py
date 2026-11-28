"""Ewaluacja na 50 seedach (limit klockow na epizod, bo dobry agent nie przegrywa)."""
import sys

import numpy as np
import torch

from FullTetrisEnv import TetrisFullEnv
from afterstate_net import make_model

PATH = sys.argv[1] if len(sys.argv) > 1 else "model/dqn/afterstate_mlp.pt"
CAP = int(sys.argv[2]) if len(sys.argv) > 2 else 1000

if __name__ == "__main__":
    ck = torch.load(PATH, map_location="cpu")
    env = TetrisFullEnv()
    net = make_model(ck["arch"], ck["d_vec"], env.H, env.W)
    net.load_state_dict(ck["state_dict"]); net.eval()
    use_grid = ck["arch"] == "cnn"
    L, Pc, dead = [], [], 0
    for seed in range(50):
        env.reset(seed=seed)
        done, lines, pieces = False, 0, 0
        while not done and pieces < CAP:
            with torch.no_grad():
                v = net(torch.as_tensor(env.cand_vec), torch.as_tensor(env.cand_grid) if use_grid else None)
                v = v.masked_fill(~torch.as_tensor(env.cand_mask), -1e9)
            _, _, term, trunc, info = env.step(int(v.argmax()))
            lines += info["lines_cleared"]; pieces += 1; done = term or trunc
        dead += int(done)
        L.append(lines); Pc.append(pieces)
        print(f"Seed {seed:02d} | lines {lines:4d} | pieces {pieces:5d} | {'przegrana' if done else 'limit'}")
    print(f"\nSrednio linii: {np.mean(L):.1f} | mediana: {np.median(L):.0f} | max: {max(L)} | "
          f"srednio klockow: {np.mean(Pc):.0f} | przegranych: {dead}/50 (limit {CAP} klockow)")

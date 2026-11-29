"""Ewaluacja na 50 seedach (limit klockow, bo dobry agent nie przegrywa).

    uv run eval_afterstate.py [model.pt] [limit_klockow] [liczba_seedow]
Zapisuje evaluation_afterstate_<arch>.csv
"""
import sys

import torch

from afterstate_net import make_model
from eval_utils import evaluate_policy

PATH = sys.argv[1] if len(sys.argv) > 1 else "model/dqn/afterstate_mlp.pt"
CAP = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
N_SEEDS = int(sys.argv[3]) if len(sys.argv) > 3 else 50

if __name__ == "__main__":
    ck = torch.load(PATH, map_location="cpu")
    net = make_model(ck["arch"], ck["d_vec"])
    net.load_state_dict(ck["state_dict"])
    net.eval()
    use_grid = ck["arch"] == "cnn"
    print(f"Ewaluacja modelu: {PATH} ({ck['arch']})\n")

    def choose(env):
        with torch.no_grad():
            v = net(torch.as_tensor(env.cand_vec), torch.as_tensor(env.cand_grid) if use_grid else None)
            v = v.masked_fill(~torch.as_tensor(env.cand_mask), -1e9)
        return int(v.argmax())

    evaluate_policy(choose, n_seeds=N_SEEDS, cap=CAP, csv_path=f"evaluation_afterstate_{ck['arch']}.csv")
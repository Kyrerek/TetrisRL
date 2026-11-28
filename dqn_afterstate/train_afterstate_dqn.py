"""DQN na wartosci stanu po ustawieniu klocka (pelne zasady: grawitacja, swap, ruch).

Uzycie:  uv run train_afterstate_dqn.py --arch mlp
         uv run train_afterstate_dqn.py --arch cnn --lr 1e-4
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from FullTetrisEnv import TetrisFullEnv
from afterstate_net import make_model
from replay import Replay

p = argparse.ArgumentParser()
p.add_argument("--arch", choices=["mlp", "cnn"], default="mlp")
p.add_argument("--steps", type=int, default=100_000)
p.add_argument("--lr", type=float, default=5e-4)
p.add_argument("--gamma", type=float, default=0.99)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--buffer", type=int, default=30_000)
p.add_argument("--learning-starts", type=int, default=1_000)
p.add_argument("--train-freq", type=int, default=2)
p.add_argument("--target-update", type=int, default=500)
p.add_argument("--eps-steps", type=int, default=10_000)
p.add_argument("--eps-final", type=float, default=0.05)
p.add_argument("--max-episode-pieces", type=int, default=2_000)
p.add_argument("--eval-every", type=int, default=10_000)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

device = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available() else "cpu")
rng = np.random.default_rng(args.seed)
torch.manual_seed(args.seed)

env = TetrisFullEnv()
A, D, H, W = env.n_actions, env.CAND_DIM, env.H, env.W
use_grid = args.arch == "cnn"
net = make_model(args.arch, D, H, W).to(device)
target = make_model(args.arch, D, H, W).to(device)
target.load_state_dict(net.state_dict())
opt = torch.optim.Adam(net.parameters(), lr=args.lr)
buf = Replay(args.buffer, A, D, H, W, use_grid)
tb = SummaryWriter(f"tb_tetris/afterstate_{args.arch}_{int(time.time())}")
os.makedirs("model/dqn", exist_ok=True)
SAVE = f"model/dqn/afterstate_{args.arch}.pt"


def T(x):
    return torch.as_tensor(x, device=device)


@torch.no_grad()
def best_action(e):
    v = net(T(e.cand_vec), T(e.cand_grid) if use_grid else None)
    v = v.masked_fill(~T(e.cand_mask), -1e9)
    return int(v.argmax().item())


def evaluate(n=5, cap=300):
    e = TetrisFullEnv()
    lines_all, pieces_all = [], []
    for s in range(1000, 1000 + n):
        e.reset(seed=s)
        done, lines, pieces = False, 0, 0
        while not done and pieces < cap:
            _, _, term, trunc, info = e.step(best_action(e))
            lines += info["lines_cleared"]; pieces += 1; done = term or trunc
        lines_all.append(lines); pieces_all.append(pieces)
    return float(np.mean(lines_all)), float(np.mean(pieces_all))


def train_step():
    b = buf.sample(args.batch, rng)
    n = args.batch
    with torch.no_grad():
        nv = target(T(b["nvec"]).view(n * A, D),
                    T(b["ngrid"]).view(n * A, H, W) if use_grid else None).view(n, A)
        nv = nv.masked_fill(~T(b["nmask"]), -1e9).max(dim=1).values
        nv = torch.where(T(b["done"]), torch.zeros_like(nv), nv)
        y = T(b["r"]) + args.gamma * nv
    v = net(T(b["vec"]), T(b["grid"]) if use_grid else None)
    loss = F.smooth_l1_loss(v, y)
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
    opt.step()
    return loss.item()


env.reset(seed=args.seed)
ep_lines, ep_pieces, recent, t0 = 0, 0, [], time.time()
for t in range(1, args.steps + 1):
    eps = max(args.eps_final, 1.0 - (1.0 - args.eps_final) * t / args.eps_steps)
    a = int(rng.choice(np.flatnonzero(env.cand_mask))) if rng.random() < eps else best_action(env)
    vec, grid = env.cand_vec[a].copy(), env.cand_grid[a].astype(np.uint8)
    _, r, term, trunc, info = env.step(a)
    trunc = trunc or ep_pieces + 1 >= args.max_episode_pieces
    buf.add(vec, grid, r, term, env.cand_vec, env.cand_grid.astype(np.uint8), env.cand_mask)
    ep_lines += info["lines_cleared"]; ep_pieces += 1
    if term or trunc:
        recent.append(ep_lines)
        tb.add_scalar("rollout/ep_lines", ep_lines, t)
        tb.add_scalar("rollout/ep_pieces", ep_pieces, t)
        ep_lines, ep_pieces = 0, 0
        env.reset()
    if t > args.learning_starts and t % args.train_freq == 0:
        tb.add_scalar("train/loss", train_step(), t)
    if t % args.target_update == 0:
        target.load_state_dict(net.state_dict())
    if t % args.eval_every == 0:
        l, pc = evaluate()
        tb.add_scalar("eval/lines", l, t); tb.add_scalar("eval/pieces", pc, t)
        print(f"step {t:7d} | eps {eps:.2f} | train lines/ep (50): {np.mean(recent[-50:]) if recent else 0:.1f} "
              f"| EVAL lines {l:.1f}, pieces {pc:.0f} | {time.time() - t0:.0f}s", flush=True)
        torch.save({"arch": args.arch, "d_vec": D, "state_dict": net.state_dict()}, SAVE)
torch.save({"arch": args.arch, "d_vec": D, "state_dict": net.state_dict()}, SAVE)
print("zapisano", SAVE)

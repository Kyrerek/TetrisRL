"""Podglad gry: klocek spada z grawitacja, agent go przesuwa/obraca/swapuje klatka po klatce."""
import sys

import pygame
import torch

from FullTetrisEnv import TetrisFullEnv
from afterstate_net import make_model

PATH = sys.argv[1] if len(sys.argv) > 1 else "model/dqn/afterstate_mlp.pt"
FPS = 30  # klatek na sekunde animacji

if __name__ == "__main__":
    pygame.init()
    clock = pygame.time.Clock()
    env = TetrisFullEnv(render_mode="human")

    def on_frame():
        env.render()
        pygame.event.pump()
        clock.tick(FPS)

    env.frame_callback = on_frame
    ck = torch.load(PATH, map_location="cpu")
    net = make_model(ck["arch"], ck["d_vec"], env.H, env.W)
    net.load_state_dict(ck["state_dict"]); net.eval()
    use_grid = ck["arch"] == "cnn"

    env.reset(seed=42)
    done, lines, pieces = False, 0, 0
    while not done and pieces < 500:
        with torch.no_grad():
            v = net(torch.as_tensor(env.cand_vec), torch.as_tensor(env.cand_grid) if use_grid else None)
            v = v.masked_fill(~torch.as_tensor(env.cand_mask), -1e9)
        _, _, term, trunc, info = env.step(int(v.argmax()))
        lines += info["lines_cleared"]; pieces += 1; done = term or trunc
    env.close(); pygame.quit()
    print("Koniec gry. Linie:", lines, "| klocki:", pieces)

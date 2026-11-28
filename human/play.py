import gymnasium as gym
import pygame
from tetris_gymnasium.envs.tetris import Tetris
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from human.input_handler import InputHandler


def human_mode():
    pygame.init()
    
    env = gym.make(
        "tetris_gymnasium/Tetris",
        render_mode="human",
        width=10,
        height=20
    )
    env.reset(seed=42)
    inputH = InputHandler()
    
    clock = pygame.time.Clock()
    terminated = False
    while not terminated:
        env.render()

        events = pygame.event.get()
        freeze = False
        for event in events:
            if event.type == pygame.KEYDOWN and event.key == pygame.K_0:
                freeze = True
        while freeze:
            events = pygame.event.get()
            for event in events:
                if event.type == pygame.KEYDOWN and event.key == pygame.K_0:
                    freeze = False
            clock.tick(10)

        action = inputH.update(events)
        
        observation, reward, terminated, truncated, info = env.step(action)
        clock.tick(10)
    env.close()
    print("Game Over!")


if __name__ == "__main__":
    human_mode()

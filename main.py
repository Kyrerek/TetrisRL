import gymnasium as gym
import pygame
from tetris_gymnasium.envs.tetris import Tetris
from wrapers import HeuristicStepWrapper
from models import ModelProtocol, HeuristicModel

def model_mode(
    model: ModelProtocol,
    wraper: gym.Wrapper,
    show=False,
    fps=30,
    max_pieces: int | None = 500,
):
    """Uruchamia model i raportuje wynik po zakończeniu gry.

    ``max_pieces`` ogranicza liczbę faktycznie postawionych klocków.
    Ustawienie ``None`` wyłącza limit.
    """
    render_mode = "human" if show else None
    if show:
          pygame.init()

    env = wraper(gym.make("tetris_gymnasium/Tetris", render_mode=render_mode, gravity=True))
    observation, info = env.reset(seed=42)

    clock = pygame.time.Clock() if show else None
    terminated = False
    truncated = False
    lines = 0
    pieces = 0
    quit_requested = False

    while not (terminated or truncated) and (
        max_pieces is None or pieces < max_pieces
    ):
        if show:
            env.render()
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (
                    event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                ):
                    quit_requested = True
                    break

            if quit_requested:
                break
        
        action = model.predict(observation)
        observation, reward, terminated, truncated, info = env.step(action)
        model.update(observation,reward,terminated,truncated,info)

        lines += int(info.get("lines_cleared", 0))
        if info.get("piece_placed", False):
            pieces += 1
        
        if show:
            clock.tick(fps)
    env.close()
    if show:
        pygame.quit()
    reason = (
        "przerwano przez użytkownika" if quit_requested else
        "przegrana" if terminated else
        "limit klocków" if max_pieces is not None and pieces >= max_pieces else
        "przerwano"
    )
    print(f"Koniec gry ({reason}). Linie: {lines} | klocki: {pieces}")




if __name__ == "__main__":
    model_mode(HeuristicModel(),HeuristicStepWrapper, show=True)

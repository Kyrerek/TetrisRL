import gymnasium as gym
from collections.abc import Callable, Sequence

from dqn_afterstate.FullTetrisEnv import TetrisFullEnv
from dqn_afterstate.GameStatsWrapper import GameStatsWrapper
from models import HeuristicModel, ModelProtocol


EnvWrapper = Callable[[gym.Env], gym.Env]
UIWrapper = Callable[[gym.Env, bool, int], gym.Env]
EnvFactory = Callable[..., gym.Env]


def wrapper_mode(
    model: ModelProtocol,
    wrappers: Sequence[EnvWrapper] = (),
    ui_wrapper: UIWrapper | None = None,
    seed: int | None = 42,
    show: bool = False,
    fps: int = 30,
    max_steps: int | None = None,
    env_factory: EnvFactory | None = None,
    **env_kwargs,
):
    """Uruchamia model w środowisku owiniętym podanymi wrapperami.

    Wrappery są nakładane od lewej do prawej, dlatego:

    ``wrappers=[WrapperA, WrapperB]`` tworzy ``WrapperB(WrapperA(env))``.

    ``wrappers`` zawiera wrappery funkcjonalne, które są nakładane od lewej
    do prawej. ``ui_wrapper`` jest nakładany osobno na końcu i otrzymuje
    argumenty ``(env, show, fps)``. Dzięki temu tryb uruchamiania nie musi
    znać szczegółów konkretnego UI.
    """

    if show:
        render_mode = "rgb_array" if ui_wrapper is not None else "human"
        env_kwargs.setdefault("render_mode", render_mode)

    if env_factory is None:
        env = gym.make("tetris_gymnasium/Tetris", **env_kwargs)
    else:
        env = env_factory(**env_kwargs)
    for wrapper in wrappers:
        env = wrapper(env)
    if ui_wrapper is not None:
        env = ui_wrapper(env, show, fps)

    try:
        observation, _ = env.reset(seed=seed)
        terminated = False
        truncated = False
        final_info = {}
        steps = 0

        while not (terminated or truncated) and (
            max_steps is None or steps < max_steps
        ):
            if show and ui_wrapper is None:
                env.render()
            action = model.predict(observation, env)
            observation, reward, terminated, truncated, info = env.step(action)
            final_info = info
            model.update(observation, reward, terminated, truncated, info)
            steps += 1

        if show and ui_wrapper is not None:
            hold = getattr(env, "hold", None)
            if callable(hold):
                hold()

        return final_info
    finally:
        env.close()


if __name__ == "__main__":
    wrapper_mode(
        HeuristicModel(),
        ui_wrapper=GameStatsWrapper,
        env_factory=TetrisFullEnv,
        show=True,
    )



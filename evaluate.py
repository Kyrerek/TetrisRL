from dqn_afterstate.eval_utils import evaluate_policy
from models import HeuristicModel


def main():
    model = HeuristicModel()
    return evaluate_policy(
        choose=lambda env: model.predict(None, env),
        n_seeds=50,
        cap=1000,
    )


if __name__ == "__main__":
    main()

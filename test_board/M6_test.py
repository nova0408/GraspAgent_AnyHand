from test_board.abstract_test import AbstractGraspAgentTesting
from training.M6_training import ASSETS, M6Env, m6_options
from utils.args import get_args


if __name__ == '__main__':
    args = get_args()
    env = M6Env(ASSETS)
    evaluator = AbstractGraspAgentTesting(args=args, **m6_options(env))
    evaluator.sim_env = env
    evaluator.initialize()
    try:
        evaluator.begin(iterations=args.steps)
    finally:
        if env.renderer is not None:
            env.renderer.close()
    print(evaluator.metric_dict)

from fiveaichess.agents.alpha_beta_agent import AlphaBetaAgent
from fiveaichess.agents.example_agent import ExampleAgent
from fiveaichess.utilities.example_utility import ExampleUtility

from fiveaichess.engines.uci_engine import UCIEngine
from fiveaichess.utilities.non_linear_eval import TaperedUtility
from fiveaichess.utilities.policy import Policy
from fiveaichess.utilities.neural_utility import NeuralUtility

if __name__ == "__main__":
    # create your utility
    utility = TaperedUtility()
    # create your agent
    #agent = ExampleAgent(utility, 5.0)
    agent = AlphaBetaAgent(NeuralUtility(), 5.0, policy=Policy())
    # create the engine
    engine = UCIEngine(agent)

    # run the engine (will loop until the game is done or exited)
    engine.run()


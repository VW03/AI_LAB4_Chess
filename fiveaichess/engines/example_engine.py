from fiveaichess.engines.uci_engine import UCIEngine
from fiveaichess.agents.improved_agent import ImprovedAgent
from fiveaichess.utilities.learned_utility import LearnedTaperedUtility


if __name__ == "__main__":

    # create the engine
    engine = UCIEngine(ImprovedAgent(LearnedTaperedUtility(), 5.0))

    # run the engine (will loop until the game is done or exited)
    engine.run()


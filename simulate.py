from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from agent import Agent
from bandit import Bandit

# Graphs are saved here, inside your homework folder.
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def save_graph(name: str) -> None:
    """Save the current Matplotlib graph as results/<name>.png."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.png"
    plt.savefig(path)
    plt.close()
    print(f"Saved {path}")


# You decide which inputs and outputs these two functions need.
def epsilon_greedy():
    """Run the simulation with the epsilon-greedy algorithm."""
    # ========= put your code here ========= #
    raise NotImplementedError("Complete epsilon_greedy() in simulate.py")
    # ====================================== #


def ucb():
    """Run the simulation with the UCB algorithm."""
    # ========= put your code here ========= #
    raise NotImplementedError("Complete ucb() in simulate.py")
    # ====================================== #


def main():
    # ========= put your code here ========= #
    # Run your experiments, plot the results, and save them with save_graph().
    raise NotImplementedError("Complete main() in simulate.py")
    # ====================================== #


if __name__ == "__main__":
    main()

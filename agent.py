class Agent:
    """Keeps what has been learned about each action."""

    def __init__(self, n: int) -> None:
        """
        Create the learnable parameters and the step count of each action.

        Args:
            n (int): Number of actions.
        """
        # ========= put your code here ========= #
        raise NotImplementedError("Complete Agent.__init__() in agent.py")
        # ====================================== #

    def update(self, action: int, reward: float) -> None:
        """
        Update the learnable parameters and the step count.

        Args:
            action (int): Index of the chosen action.
            reward (float): Reward received from that action.
        """
        # ========= put your code here ========= #
        raise NotImplementedError("Complete Agent.update() in agent.py")
        # ====================================== #

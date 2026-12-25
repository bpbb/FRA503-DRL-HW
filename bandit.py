class Bandit:
    """A set of bandits, each with its own hidden reward distribution."""

    def __init__(self, n: int) -> None:
        """
        Create the bandits.

        Args:
            n (int): Number of bandits.
        """
        # ========= put your code here ========= #
        raise NotImplementedError("Complete Bandit.__init__() in bandit.py")
        # ====================================== #

    def get_reward(self, action: int) -> float:
        """
        Return a reward from the chosen bandit.

        Args:
            action (int): Index of the chosen bandit.
        """
        # ========= put your code here ========= #
        raise NotImplementedError("Complete Bandit.get_reward() in bandit.py")
        # ====================================== #

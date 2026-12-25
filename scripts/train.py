"""Train an agent in your Cartpole environment.

    ~/IsaacLab/isaaclab.sh -p scripts/train.py

Your environment is in cartpole/cartpole_env_cfg.py. Results are saved in the logs folder.
"""

import os
import runpy
import sys

if "ISAACLAB_PATH" not in os.environ:
    sys.exit("Run this file with: ~/IsaacLab/isaaclab.sh -p scripts/train.py")

HW_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ISAAC_RL_DIR = os.path.join(os.environ["ISAACLAB_PATH"], "scripts", "reinforcement_learning")

# save results in the homework folder, and let Python find both your environment and Isaac Lab's scripts
os.chdir(HW_DIR)
sys.path[:0] = [ISAAC_RL_DIR, HW_DIR]

import cartpole  # noqa: E402, F401  (registers HW0-Cartpole-v0)

# Default options. Anything you type after train.py is added at the end and replaces them.
DEFAULTS = ["--rl_library", "sb3", "--task", "HW0-Cartpole-v0", "--num_envs", "64", "--max_iterations", "300", "--log_interval", "10000"]

script = os.path.join(ISAAC_RL_DIR, "train.py")
sys.argv = [script] + DEFAULTS + sys.argv[1:]
runpy.run_path(script, run_name="__main__")

"""Watch a trained agent. Without options, this plays your latest run.

    ~/IsaacLab/isaaclab.sh -p scripts/play.py
    ~/IsaacLab/isaaclab.sh -p scripts/play.py --checkpoint logs/sb3/HW0-Cartpole-v0/<date_time>/model.zip
"""

import os
import runpy
import sys

if "ISAACLAB_PATH" not in os.environ:
    sys.exit("Run this file with: ~/IsaacLab/isaaclab.sh -p scripts/play.py")

HW_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ISAAC_RL_DIR = os.path.join(os.environ["ISAACLAB_PATH"], "scripts", "reinforcement_learning")

# save results in the homework folder, and let Python find both your environment and Isaac Lab's scripts
os.chdir(HW_DIR)
sys.path[:0] = [ISAAC_RL_DIR, HW_DIR]

import cartpole  # noqa: E402, F401  (registers HW0-Cartpole-v0)

# Default options. Anything you type after play.py is added at the end and replaces them.
DEFAULTS = ["--rl_library", "sb3", "--task", "HW0-Cartpole-v0", "--num_envs", "32", "--viz", "kit"]

script = os.path.join(ISAAC_RL_DIR, "play.py")
sys.argv = [script] + DEFAULTS + sys.argv[1:]
runpy.run_path(script, run_name="__main__")

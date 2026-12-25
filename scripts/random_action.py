"""Script to run random actions, to check that the environment works."""

import argparse
import sys
import os

from isaaclab.app import AppLauncher

# let Python find the cartpole and algorithms folders
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
# always save results in the homework folder
os.chdir(PROJECT_DIR)

# add argparse arguments
parser = argparse.ArgumentParser(description="Run random actions in a CartPole task.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default="Stabilize-Isaac-Cartpole-v0", help="Name of the task.")
parser.add_argument("--seed", type=int, default=42, help="Random seed of the environment.")


# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# open a window by default. Add --viz none to run without it
parser.set_defaults(visualizer=["kit"])
args_cli = parser.parse_args()

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# Everything below needs the simulator to be running.

import gymnasium as gym
import torch

from isaaclab_tasks.utils import parse_env_cfg

import cartpole  # noqa: F401  (registers the tasks)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False

def random_scaled_tensor(value_range):
    rand_tensor = torch.rand((1, 1))  
    scaled_tensor = (rand_tensor * 2 - 1) * value_range
    return scaled_tensor

def main():
    """Run random actions."""
    # parse configuration
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.seed = args_cli.seed

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # ==================================================================== #
    # ========================= Can be modified ========================== #

    n_episodes = 1000

    # reset environment
    obs, _ = env.reset()
    timestep = 0
    # simulate environment
    while simulation_app.is_running():
        # run everything in inference mode
        with torch.inference_mode():
        
            for episode in range(n_episodes):

                obs, _ = env.reset()
                done = False

                while not done:
                    action = random_scaled_tensor(10)
                    
                    # env stepping
                    next_obs, reward, terminated, truncated, _ = env.step(action)

                    done = terminated or truncated
                    obs = next_obs

        if args_cli.video:
            timestep += 1
            # Exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break

    # ==================================================================== #

    # close the simulator
    env.close()

if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()

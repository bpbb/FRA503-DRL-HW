"""Script to play a trained RL agent."""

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
parser = argparse.ArgumentParser(description="Play a function approximation RL agent.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during playing.")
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
from datetime import datetime

from isaaclab_tasks.utils import parse_env_cfg

import cartpole  # noqa: F401  (registers the tasks)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def main():
    """Play with a trained agent."""

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.seed = args_cli.seed

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join("videos", args_cli.task, "play", datetime.now().strftime("%Y-%m-%d_%H-%M-%S")),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos to:", video_kwargs["video_folder"])
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # ==================================================================== #
    # ========================= Can be modified ========================== #

    # ------------------------------------------------------------------ #
    # from algorithms.Linear_Q    import Linear_QN     as Algorithm
    # from algorithms.DQN          import DQN           as Algorithm
    # from algorithms.MC_REINFORCE import MC_REINFORCE  as Algorithm
    # from algorithms.AC            import AC            as Algorithm
    # from algorithms.A2C           import A2C           as Algorithm
    # from algorithms.PPO           import PPO           as Algorithm
    # from algorithms.TD3           import TD3           as Algorithm
    # from algorithms.SAC           import SAC           as Algorithm

    # ------------------------------------------------------------------ #
    # Device & naming
    # ------------------------------------------------------------------ #
    device = torch.device(
        "cuda" if torch.cuda.is_available() else
        "mps"  if torch.backends.mps.is_available() else
        "cpu"
    )
    print("device:", device)

    task_name      = str(args_cli.task).split("-")[0]   # "Stabilize" or "SwingUp"
    Algorithm_name = "DQN"                              # update this to match your import
    n_episodes     = 10


    agent = None #Algorithm


    model_dir      = os.path.join("model", task_name, Algorithm_name)
    model_filename = f"{Algorithm_name}_final.pth"
    agent.load_model(model_dir, model_filename)
    print(f"Loaded: {os.path.join(model_dir, model_filename)}")

    obs, _ = env.reset()
    timestep = 0

    while simulation_app.is_running():
        with torch.inference_mode():

            for episode in range(n_episodes):
                
                # ========= put your code here ========= #
                pass
                # ====================================== # 

        break
    # ==================================================================== #

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()

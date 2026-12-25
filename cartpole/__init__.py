# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Adapted from Isaac Lab v3.0.0-beta2.patch1 for FRA503 Homework 0.

"""Registers your Cartpole environment, so that train.py and play.py can find it by name."""

import gymnasium as gym

gym.register(
    id="HW0-Cartpole-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        # the environment: actions, observations, events, rewards, terminations
        "env_cfg_entry_point": f"{__name__}.cartpole_env_cfg:CartpoleEnvCfg",
        # the training algorithm (PPO) and its settings
        "sb3_cfg_entry_point": f"{__name__}.agents:sb3_ppo_cfg.yaml",
    },
)

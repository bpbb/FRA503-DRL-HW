# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Adapted from Isaac Lab v3.0.0-beta2.patch1 for FRA503 Homework 3.

"""Registers the Cart-Pole tasks, so that the scripts can find them by name."""

import gymnasium as gym

gym.register(
    id="Stabilize-Isaac-Cartpole-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.stabilize_env_cfg:Stabilize_CartpoleEnvCfg"},
)

gym.register(
    id="SwingUp-Isaac-Cartpole-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.swing_up_env_cfg:SwingUP_CartpoleEnvCfg"},
)

# Homework 0: First Trial with Cartpole

Before you start, read the **[rules](https://github.com/bpbb/FRA503-DRL-HW/blob/main/README.md#rules-read-first)** and finish the **[setup](https://github.com/bpbb/FRA503-DRL-HW/blob/main/README.md#setup)** on the main page.

In this homework you will train your first agent in Isaac Lab, then design your own experiments to find out what shapes its behavior. You will not write any RL algorithm yet.

### What you should know at the end

You should be able to explain, in your own words:

- What the state, action, reward, and end of an episode are in this task, and where each one is defined in the code
- How to train an agent, read its learning curves, and watch it play
- How your changes affected the agent, and why
- How you decide if an agent is good

---

## 1. The task

Cartpole is a pole attached to a cart that slides along a track. The agent must push the cart left and right to keep the pole upright.

![Animation of four cartpoles in the simulator. The carts move along yellow tracks and bring the poles upright.](docs/cartpole.gif)

*Four cartpoles in Isaac Lab, balanced by a trained agent.*

---

## 2. Explore the code

This homework has its own copy of the Cartpole environment. You can change anything in it, and the original in `~/IsaacLab` stays untouched.

Download it into your own folder ([Step 1 of the setup](https://github.com/bpbb/FRA503-DRL-HW/blob/main/README.md#step-1-open-isaac-lab)):

```bash
cd ~/FRA503/<student_id>
git clone -b hw0 https://github.com/bpbb/FRA503-DRL-HW.git <your folder name>
cd <your folder name>
```

```
cartpole/
├── cartpole_env_cfg.py     the environment: start here
├── rewards.py              a reward function written for Cartpole
├── agents/
│   └── sb3_ppo_cfg.yaml    settings of the training algorithm (PPO)
└── __init__.py             gives the environment its name, HW0-Cartpole-v0
scripts/
├── train.py                trains an agent in your environment
└── play.py                 shows a trained agent
```

Read [`cartpole_env_cfg.py`](cartpole/cartpole_env_cfg.py) and work out what each class does. Homework 2 and 3 use the same structure.

---

## 3. Watch it without learning

These two agents do not learn. The first does nothing, and the second pushes the cart at random. Press `Ctrl+C` to stop.

```bash
~/IsaacLab/isaaclab.sh -p ~/IsaacLab/scripts/environments/zero_agent.py --task Isaac-Cartpole-v0 --num_envs 32
```

```bash
~/IsaacLab/isaaclab.sh -p ~/IsaacLab/scripts/environments/random_agent.py --task Isaac-Cartpole-v0 --num_envs 32
```

Watch when each episode ends, and compare it with what you read in the code.

---

## 4. Train an agent

**Train.** This takes about 1 to 3 minutes, and no window opens.

```bash
~/IsaacLab/isaaclab.sh -p scripts/train.py
```

Each run is saved in its own folder, `logs/sb3/HW0-Cartpole-v0/<date_time>/`.

**View the learning curves.** Open <http://localhost:6006> in a browser after running this. Start with `rollout/ep_rew_mean` (average total reward per episode) and `rollout/ep_len_mean` (average episode length).

```bash
~/IsaacLab/isaaclab.sh -p -m tensorboard.main --logdir logs/sb3/HW0-Cartpole-v0
```

**Watch your agent.** This plays your latest run. To play another one, add `--checkpoint logs/sb3/HW0-Cartpole-v0/<date_time>/model.zip`.

```bash
~/IsaacLab/isaaclab.sh -p scripts/play.py
```

---

## 5. Design your own experiments

Change something in the `cartpole` folder, train again, and find out how the agent changes. The rewards are a good place to start, but you can change any part of the environment or the training settings.

What to change, how much, and how many experiments to run are up to you. Before each one, decide what you want to find out and what you expect to happen. Afterwards, make sure you can explain the result, especially if it surprised you.

---

## 6. What to submit

A report of **5 pages or less** that covers:

- What you did and what you expected
- Your results, with graphs
- What you learned from the experiments

The format is up to you.

---

## Optional reading

- [Creating a manager-based base environment][base-env]
- [Creating a manager-based RL environment][rl-env]
- [Training with an RL agent][training]

[base-env]: https://github.com/isaac-sim/IsaacLab/blob/v3.0.0-beta2.patch1/docs/source/tutorials/03_envs/create_manager_base_env.rst
[rl-env]: https://github.com/isaac-sim/IsaacLab/blob/v3.0.0-beta2.patch1/docs/source/tutorials/03_envs/create_manager_rl_env.rst
[training]: https://github.com/isaac-sim/IsaacLab/blob/v3.0.0-beta2.patch1/docs/source/tutorials/03_envs/run_rl_training.rst

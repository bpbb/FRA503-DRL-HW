# Homework 2: Cart-Pole with Table-based RL

Before you start, read the **[rules](https://github.com/bpbb/FRA503-DRL-HW/blob/main/README.md#rules-read-first)** and finish the **[setup](https://github.com/bpbb/FRA503-DRL-HW/blob/main/README.md#setup)** on the main page.

In this homework you will write four table-based RL algorithms and use them to balance a pole on a moving cart: Monte Carlo, SARSA, Q-Learning, and Double Q-Learning.

### What you should know at the end

You should be able to explain, in your own words:

- How each algorithm learns without knowing the model of the environment
- The strengths and weaknesses of the four algorithms
- How you used a table for a problem with continuous states and actions, and what that costs

---

## 1. The task

**Stabilize.** The pole starts almost upright, and the agent must keep it from falling. This is the task that is graded.

![Animation of the Stabilize task. The pole starts near upright and the cart moves under it.](docs/stabilize.gif)

**Swing-up (optional).** The pole starts hanging down, and the agent must swing it up and keep it there.

![Animation of the Swing-up task. The pole hangs below the cart and swings.](docs/swing_up.gif)

*Both animations show random actions, before any learning.*

---

## 2. Explore the code

Download the homework into your own folder ([Step 1 of the setup](https://github.com/bpbb/FRA503-DRL-HW/blob/main/README.md#step-1-open-isaac-lab)):

```bash
cd ~/FRA503/<student_id>
git clone -b hw2 https://github.com/bpbb/FRA503-DRL-HW.git <your folder name>
cd <your folder name>
```

```
algorithms/                  you write these
├── RL_base.py               shared by all algorithms
├── MC.py                    Monte Carlo
├── SARSA.py                 SARSA
├── Q_Learning.py            Q-Learning
└── Double_Q_Learning.py     Double Q-Learning
scripts/
├── train.py                 trains an agent (you complete this)
├── play.py                  plays a trained agent (you complete this)
└── random_action.py         moves the cart at random
cartpole/                    the environment
├── stabilize_env_cfg.py     the Stabilize task: start here
├── swing_up_env_cfg.py      the Swing-up task
├── rewards.py               reward functions
└── events.py                reset functions
```

Read [`stabilize_env_cfg.py`](cartpole/stabilize_env_cfg.py) first. It has the same structure as Homework 0. Then check that everything works, and press `Ctrl+C` to stop:

```bash
~/IsaacLab/isaaclab.sh -p scripts/random_action.py
```

---

## 3. Write the agent

The states and actions of this task are continuous, but a Q-table needs discrete ones. Turning one into the other is part of your work.

**In `RL_base.py`,** complete:

- `discretize_state()`: continuous state to discrete state
- `get_discretize_action()`: choose an action with the epsilon-greedy policy
- `mapping_action()`: discrete action to continuous action
- `decay_epsilon()`: reduce exploration over time

**In each algorithm file,** complete `update()`, and decide which inputs it needs.

Saving and loading the Q-table is already written. You may add your own functions.

---

## 4. Train and play

Complete the "Can be modified" area in `train.py` and `play.py`. They will not run until you replace every `None`. Both use Q-Learning as the example, so change them for the other algorithms.

**Train.** The Q-table is saved every 100 episodes in `q_value/Stabilize/<algorithm>/`.

```bash
~/IsaacLab/isaaclab.sh -p scripts/train.py
```

**Play.** Use the same parameters as in training, and set `episode` to match the file you want to load.

```bash
~/IsaacLab/isaaclab.sh -p scripts/play.py
```

For the optional Swing-up task, add `--task SwingUp-Isaac-Cartpole-v0` to any of these commands. You can also add `--seed <number>` to change the random seed, or `--video` to record a video.

---

## 5. Evaluate

Design your own experiments to compare the four algorithms in two ways:

- **Learning efficiency:** how well the agent learns to get higher rewards
- **Deployment performance:** how well the trained agent balances the pole

From your results, find out which algorithm performs best and why, and how the resolution of the states and actions affects learning.

What data to collect, which parameters to use, and how to show the results are up to you. A 3D surface plot of the Q-values is one idea.

---

## 6. What to submit

Submit your **presentation slides**, and book a slot to present your work at the end of class.

Your presentation should cover:

- What you did and what you expected
- Your results, with graphs
- What you learned from comparing the algorithms

The format is up to you.

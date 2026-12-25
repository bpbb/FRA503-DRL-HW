# Homework 3: Cart-Pole with Function Approximation

Before you start, read the **[rules](https://github.com/bpbb/FRA503-DRL-HW/blob/main/README.md#rules-read-first)** and finish the **[setup](https://github.com/bpbb/FRA503-DRL-HW/blob/main/README.md#setup)** on the main page.

In this homework you will solve the same task as Homework 2, but with linear functions and neural networks instead of a table. You will write at least five algorithms and compare them.

### What you should know at the end

You should be able to explain, in your own words:

- How function approximation replaces a table in a continuous state space
- When to use value-based, policy-based, and actor-critic methods
- The difference between on-policy and off-policy learning, and what experience replay is for
- How parallel environments change the training loop
- How Monte Carlo and Temporal Difference advantage estimation differ in bias and variance
- Optional: how the maximum entropy objective in SAC makes exploration part of the goal

---

## 1. The task

The task is **Stabilize**, the same as in Homework 2: keep the pole from falling. **Swing-up** is optional and not graded.

![Animation of a trained agent keeping the pole upright in several environments.](docs/trained.gif)

*A trained agent, shown in several environments.*

![Animation of many cartpoles being trained at the same time.](docs/parallel_training.gif)

*Training in many environments at the same time.*

---

## 2. Choose your algorithms

These four are required:

- Linear Q-Learning
- Deep Q-Network (DQN)
- MC REINFORCE
- Actor-Critic (AC)

Choose **at least one** more:

- Advantage Actor-Critic (A2C)
- Proximal Policy Optimization (PPO)
- Twin Delayed DDPG (TD3)
- Soft Actor-Critic (SAC)

For each one you implement, explain in your presentation:

- Its type: value-based, policy-based, or actor-critic
- Its policy: stochastic or deterministic
- How it learns: on-policy or off-policy
- The action space it supports: discrete, continuous, or both
- How it balances exploration and exploitation

---

## 3. Explore the code

Download the homework into your own folder ([Step 1 of the setup](https://github.com/bpbb/FRA503-DRL-HW/blob/main/README.md#step-1-open-isaac-lab)):

```bash
cd ~/FRA503/<student_id>
git clone -b hw3 https://github.com/bpbb/FRA503-DRL-HW.git <your folder name>
cd <your folder name>
```

```
algorithms/                  you write these
├── RL_base_function.py      shared by all algorithms
├── Linear_Q.py, DQN.py, MC_REINFORCE.py, AC.py
├── A2C.py, PPO.py, TD3.py, SAC.py
├── storage/                 buffers and base classes (already written)
└── networks/                neural network for the actor and critic (already written)
scripts/
├── train.py                 trains an agent (you complete this)
├── play.py                  plays a trained agent (you complete this)
└── random_action.py         moves the cart at random
cartpole/                    the environment, the same as in Homework 2
```

Read the files in `storage/` and `networks/` before you use them. Each algorithm builds on one of these base classes:

```
BaseAlgorithm                Linear Q-Learning, MC REINFORCE
├── OnPolicyAlgorithm        AC, A2C, PPO
└── OffPolicyAlgorithm       DQN, TD3, SAC
```

Check that everything works, and press `Ctrl+C` to stop:

```bash
~/IsaacLab/isaaclab.sh -p scripts/random_action.py
```

---

## 4. Write the agents

**In `RL_base_function.py`,** complete:

- `scale_action()`: discrete action to continuous action
- `decay_epsilon()`: reduce exploration over time

**In each algorithm file you choose,** complete every "put your code here" area. Together, they let the agent select an action, calculate the loss, update the policy, run the training loop, and save and load the model.

You may add your own functions.

---

## 5. Train and play

Complete the "Can be modified" area in `train.py` and `play.py`. They will not run until you import your algorithm, set its parameters, and create the agent.

**Train.** The model and a graph of the episode lengths are saved in `model/Stabilize/<algorithm>/`. Close the graph window to finish.

```bash
~/IsaacLab/isaaclab.sh -p scripts/train.py
```

**Play.**

```bash
~/IsaacLab/isaaclab.sh -p scripts/play.py
```

For the optional Swing-up task, add `--task SwingUp-Isaac-Cartpole-v0` to any of these commands. You can also add `--num_envs <number>` to train in parallel, `--seed <number>` to change the random seed, or `--video` to record a video.

---

## 6. Evaluate

Compare **every** algorithm you implemented, in two ways:

- **Learning efficiency:** how quickly the agent reaches long episodes. Plot episode length against training episode, with all algorithms on the same axes.
- **Deployment performance:** how well the trained agent performs in `play.py`. Use the deterministic action, not a sampled one.

The parameters and any other experiments are up to you. Make sure you can explain why the algorithms perform differently.

---

## 7. What to submit

Submit your **presentation slides**, and book a slot to present your work at the end of class.

Your presentation should cover:

- A short description of each algorithm (section 2)
- What you did and what you expected
- Your results, with graphs
- What you learned from comparing the algorithms

The format is up to you.

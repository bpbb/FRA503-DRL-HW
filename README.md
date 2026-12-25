# Homework 1: Multi-armed Bandit

Before you start, read the **[rules](https://github.com/bpbb/FRA503-DRL-HW/blob/main/README.md#rules-read-first)** on the main page.

In this homework you will build a multi-armed bandit from scratch and use it to compare two ways of exploring: epsilon-greedy and UCB. It does not use Isaac Lab.

### What you should know at the end

You should be able to explain, in your own words:

- How your agent learns which bandit is best, using only the rewards it receives
- How epsilon-greedy and UCB each balance exploration and exploitation
- How your parameters affected the results, and why

---

## 1. The task

There are several bandits. Each one gives random rewards from its own hidden distribution. At every step, the agent chooses one bandit and receives a reward. It must find out which bandits are good while collecting as much reward as it can.

---

## 2. Build it

Download the homework into your own folder:

```bash
cd ~/FRA503/<student_id>
git clone -b hw1 https://github.com/bpbb/FRA503-DRL-HW.git <your folder name>
cd <your folder name>
```

The files are only a starting point. Complete the parts marked `put your code here`:

- **[`bandit.py`](bandit.py):** a class that creates `n` bandits, each with its own hidden reward distribution, and has a function that returns a reward.
- **[`agent.py`](agent.py):** a class that keeps its learnable parameters and a step count for each action, and has a function that updates them.
- **[`simulate.py`](simulate.py):** the script that runs your experiments.

You may change the inputs and add your own functions or files.

Run it with normal Python. On a FIBO computer, NumPy and Matplotlib are already in the Isaac environment:

```bash
source ~/isaac-sim-env/bin/activate
python simulate.py
```

It stops with `NotImplementedError` until you complete the code. Graphs saved with `save_graph()` go to the `results/` folder.

This homework does not need a GPU, so you can also use your own computer.

---

## 3. Epsilon-greedy

Implement the epsilon-greedy algorithm in `simulate.py`. Plot timesteps against reward for each bandit, and analyze the result.

---

## 4. UCB

Implement the UCB (Upper Confidence Bound) algorithm in `simulate.py`. Plot timesteps against reward for each bandit, and analyze the result.

---

## 5. What to submit

Submit your **presentation slides**, and book a slot to present your work at the end of class.

Your presentation should cover:

- What you did and what you expected
- Your results, with graphs
- What you learned from comparing the two algorithms

The format is up to you.

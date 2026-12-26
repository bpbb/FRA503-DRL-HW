# FRA503 DRL - Homework

## Rules: read first

### General rules

1. **Use the [student sheet](https://docs.google.com/spreadsheets/d/13QNkNm-it9tle1NgsZXTyva6xDxBn3TxePYz7u2pdts/edit?usp=sharing)** to sign up your pair and book your presentation slots.
2. **Work in pairs.** Write your names in the `Pairs` tab of the student sheet **before 15 January 2027**. If you have any problem with pairing, contact the TA.
3. **Use the same Isaac versions as the course**, listed [here](#install-on-your-own-computer). Commands from other versions may not work.
4. **Plagiarism is not allowed.** You can discuss ideas with other pairs, but do not copy their code, results, slides, or report.
5. **You can use AI tools, but clearly say which parts came from AI.** You must understand and be able to explain everything you submit or present.
6. **Submit on time.** Late work loses 10% of its score for each day, and part of a day counts as a full day. After 3 days, the score is 0.
7. **Book a presentation slot.** After submitting the assignment in Google Classroom, every pair must book a slot for each of Homework 1, 2, and 3, in the `Presentation slots` tab of the student sheet.

### Rules for FIBO computers

These computers are shared by many students.

**Before you use a computer**

1. **Book it first** at <https://kmutt-comlab.onrender.com/login>. You need to sign up the first time.
2. **Read the policy page** before your first booking. It has the full rules for using the lab computers, and you must follow them. **There is a penalty if you do not.**
3. When you book, tick the **DRL subject** as the objective of use.
4. The maximum booking time depends on the current homework. The TA sets the limit and will change it for later homework.
5. You can book more than one slot. Book only the time your work needs, so that others can use the computer too.
6. **You are responsible for everything that happens during your booking**, including anything done by an AI agent you use.

**While you use it**

1. **Do not install anything for Isaac.** Isaac Sim and Isaac Lab are already installed and ready to use. Do not install, update, or reinstall Isaac Sim, Isaac Lab, Python packages, or GPU drivers.
2. Do not edit, move, rename, or delete these two folders or anything inside them. You may open files there to read them.
   - `~/IsaacLab`: Isaac Lab
   - `~/isaac-sim-env`: Isaac Sim and its Python packages
3. Run all commands from your own folder, not from `~/IsaacLab`. Your results are saved in the folder you run from. [Step 1](#step-1-open-isaac-lab) shows how.
4. Keep all your work in one folder named with both student IDs. There is no fixed format, just make it clear that the folder is yours. Do not change or delete anything outside your folder, including hidden folders.
5. Before you run anything, check what the computer has free, and do not run more than it can handle:
   - GPU memory: `nvidia-smi`
   - Storage: `df -h ~`
   - RAM: `free -h`

   If there is not enough free, use a smaller `--num_envs` or delete your own old results.

**Before your booking ends**

1. **Everything still running will be shut down when your booking ends.** Before then, save your work and close everything yourself:
   - Simulator windows and other programs
   - Anything running in a terminal, such as training or TensorBoard
   - Background tasks, including ones started by an AI agent
2. Copy your work somewhere else. Do not leave your only copy on a FIBO computer. **If your files are lost, no one else is responsible for them.**
3. Sign out of your accounts, such as GitHub and Google. Do not shut the computer down.

**If you have any problem with a FIBO computer or with Isaac**, contact the TA. Do not try to fix it by reinstalling.

**If you need to move files from one FIBO computer to another**, contact the TA.

## Homework

Each homework is on its own branch. Read all the details of your current homework and make sure you understand them before you start.

You can look ahead at later homework, but you do not need to do it before it is assigned. It may still change until then.

| Homework | Topic | Branch |
|---|---|---|
| **Homework 0** | First trial with Cartpole | [`hw0`](https://github.com/bpbb/FRA503-DRL-HW/tree/hw0) |
| **Homework 1** | Multi-armed bandit | [`hw1`](https://github.com/bpbb/FRA503-DRL-HW/tree/hw1) |
| **Homework 2** | Cart-Pole with table-based RL | [`hw2`](https://github.com/bpbb/FRA503-DRL-HW/tree/hw2) |
| **Homework 3** | Cart-Pole with function approximation | [`hw3`](https://github.com/bpbb/FRA503-DRL-HW/tree/hw3) |

To download a homework, run this from your own folder ([Step 1](#step-1-open-isaac-lab)) with its branch name. For example, for Homework 0:

```bash
git clone -b hw0 https://github.com/bpbb/FRA503-DRL-HW.git <your folder name>
```

---

# Setup

- **FIBO computer:** [book a computer](https://kmutt-comlab.onrender.com/login), then go straight to [Step 1](#step-1-open-isaac-lab).
- **Your own computer:** [install Isaac first](#install-on-your-own-computer), then come back to Step 1.

## Step 1: Open Isaac Lab

**First time only:** create one folder for your pair. Replace `<student_ids>` with both student IDs, such as `6701_6702`. There is no fixed format, just make it clear that it is your work. Do not use spaces in the name.

```bash
mkdir -p ~/FRA503/<student_ids>
```

**Every time you open a new terminal:** turn on the Isaac environment and go to your folder.

```bash
source ~/isaac-sim-env/bin/activate
cd ~/FRA503/<student_ids>
```

Your prompt should now start with `(isaac-sim-env)`. Run Step 2 from this folder. When you work on a homework, go into its folder first.


## Step 2: Check that it works

**Note:** Every homework comes with its own scripts. They are in your homework folder, not in `~/IsaacLab`, so go into your homework folder before you run them.

Because you are outside the `~/IsaacLab` folder, every Isaac command must start with `~/IsaacLab/isaaclab.sh`. To run a Python script, add `-p` and the path of the script:

```bash
# A homework script, from inside your homework folder
~/IsaacLab/isaaclab.sh -p scripts/<script name>.py

# A script that comes with Isaac Lab, from any folder
~/IsaacLab/isaaclab.sh -p ~/IsaacLab/scripts/<path to the script>.py
```

Homework 1 does not use Isaac, so its scripts run with normal Python.

Now check that Isaac Lab works:

```bash
~/IsaacLab/isaaclab.sh -p ~/IsaacLab/scripts/environments/list_envs.py --keyword Isaac-Cartpole-v0
```

You should see a table with one task, `Isaac-Cartpole-v0`.

Then open the simulator window:

```bash
~/IsaacLab/isaaclab.sh -p ~/IsaacLab/scripts/tutorials/00_sim/create_empty.py --viz kit
```

You should see a window with an empty scene. The first launch can take several minutes.

Press `Ctrl+C` in the terminal to stop it.

---

## Common problems

| Problem | Fix |
|---|---|
| `No module named ...` (such as `'lazy_loader'` or `'isaacsim'`) | The Isaac environment is not on in this terminal. Run `source ~/isaac-sim-env/bin/activate`. |
| `isaaclab.sh: No such file or directory` | Type the full path: `~/IsaacLab/isaaclab.sh`. |
| `the following arguments are required: --rl_library` | You are inside the `scripts` folder. Go back to the main homework folder, and run the command exactly as written, such as `-p scripts/train.py`. |
| You cannot find your results | Look inside your homework folder: `logs` (Homework 0), `q_value` (Homework 2), or `model` (Homework 3). |
| No window opens | Add `--viz kit` to the command. |
| `CUDA out of memory` | Close your other simulator windows, or use a smaller `--num_envs`. On a FIBO computer, someone else may be using the GPU. |

---

## Install on your own computer

**Skip this section on FIBO computers.**

**You need:** Ubuntu 22.04 or 24.04, an NVIDIA GPU with 16 GB of VRAM or more, 32 GB of RAM, and NVIDIA driver 580.95.05 or newer. If your computer does not meet this, use one at FIBO.

**Use exactly these versions**, which match the FIBO computers:

| Software | Version |
|---|---|
| Isaac Lab | `v3.0.0-beta2.patch1` |
| Isaac Sim | `6.0.1` |
| Python | `3.12` |

**1. Install the basic tools and [uv](https://docs.astral.sh/uv/getting-started/installation/)**

```bash
sudo apt install git curl cmake build-essential
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Close the terminal and open a new one.

**2. Create the Python environment**

```bash
uv venv --python 3.12 --seed ~/isaac-sim-env
source ~/isaac-sim-env/bin/activate
uv pip install --upgrade pip
```

**3. Install Isaac Sim and PyTorch** (a large download)

```bash
uv pip install "isaacsim[all,extscache]==6.0.1.0" --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match --prerelease=allow
uv pip install -U torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
```

**4. Install Isaac Lab**

```bash
git clone --branch v3.0.0-beta2.patch1 https://github.com/isaac-sim/IsaacLab.git ~/IsaacLab
cd ~/IsaacLab
./isaaclab.sh --install
```

**5. Start it once and accept the license**

```bash
isaacsim
```

Type `Yes` when asked. The first start can take more than 10 minutes. Close the window when it has loaded, then go to **[Step 1](#step-1-open-isaac-lab)**.

Stuck? See the [official guide for this version](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0-beta2.patch1/docs/source/setup/installation/pip_installation.rst).

---

# Learning resources


**Isaac Lab** (the RL framework used in the homework)

- [Isaac Lab tutorials](https://github.com/isaac-sim/IsaacLab/tree/v3.0.0-beta2.patch1/docs/source/tutorials): step-by-step guides for the version we use. The code is in `~/IsaacLab/scripts/tutorials`.
- [Getting Started with Isaac Lab](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/index.html): free NVIDIA course.
- [List of environments](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0-beta2.patch1/docs/source/overview/environments.rst): all the robots and tasks you can try.
- [Isaac Lab on GitHub](https://github.com/isaac-sim/IsaacLab): source code. Search its [Discussions](https://github.com/isaac-sim/IsaacLab/discussions) when you are stuck.

**Isaac Sim** (the simulator that Isaac Lab runs on)

- [Getting Started with Isaac Sim](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-sim/latest/index.html): free NVIDIA course.
- [Isaac Sim 6.0.1 documentation](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/index.html)
- [Isaac Sim on GitHub](https://github.com/isaac-sim/IsaacSim) and the [NVIDIA forum](https://forums.developer.nvidia.com/c/omniverse/simulation/69)

**Tools**

- [PyTorch basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html)
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/en/master/): the RL library used in Homework 0.

Online guides may be written for a different Isaac version, so their commands may not match ours.
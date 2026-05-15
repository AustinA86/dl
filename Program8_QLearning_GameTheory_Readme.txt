# PROGRAM 8
## Game Theory using Reinforcement Learning via Q-Learning

# 1. AIM

To demonstrate Game Theory using Reinforcement Learning through Q-Learning applied to the Two-Player Iterated Prisoner's Dilemma problem.

# 2. OBJECTIVE

- Understand Game Theory concepts
- Learn Q-Learning algorithm
- Implement Iterated Prisoner’s Dilemma
- Train two agents using Reinforcement Learning
- Learn rewards, policies, and Q-values

# 3. REQUIREMENTS

## Software Required

- Python 3.10+
- Jupyter Notebook / VS Code / Google Colab

## Python Libraries

- numpy
- random

# 4. INSTALLATION STEPS

## STEP 1 — Create Project Folder

Create folder:

DLRL_LAB_PROGRAM_8

## STEP 2 — Open Terminal Inside Folder

### Windows

cd DLRL_LAB_PROGRAM_8

### Linux/Mac

cd DLRL_LAB_PROGRAM_8

## STEP 3 — Create Virtual Environment

python -m venv venv

Activate environment:

### Windows

venv\Scripts\activate

### Linux/Mac

source venv/bin/activate

## STEP 4 — Install Required Libraries

pip install numpy

## STEP 5 — Verify Installation

pip list

# 5. CREATE PROGRAM FILE

Create file:

program8_qlearning_game_theory.py

# 6. COMPLETE CODE

```python
# =========================================================
# PROGRAM 8
# Q-Learning for Iterated Prisoner's Dilemma
# =========================================================

# Import Libraries
import random
import numpy as np

# =========================================================
# Step 1: Define Actions
# =========================================================

COOPERATE = 0
DEFECT = 1

actions = [COOPERATE, DEFECT]

# =========================================================
# Step 2: Payoff Matrix
# =========================================================

# (reward_A, reward_B)

payoff = {

    (COOPERATE, COOPERATE): (3, 3),

    (COOPERATE, DEFECT): (0, 5),

    (DEFECT, COOPERATE): (5, 0),

    (DEFECT, DEFECT): (1, 1)
}

# =========================================================
# Step 3: Q-Learning Parameters
# =========================================================

alpha = 0.1       # Learning rate

gamma = 0.9       # Discount factor

epsilon = 0.1     # Exploration rate

episodes = 5000

# =========================================================
# Step 4: Define States
# =========================================================

# Previous actions of both players

states = [

    (a, b)

    for a in actions

    for b in actions
]

# =========================================================
# Step 5: Initialize Q-Tables
# =========================================================

Q_A = {

    (s, a): 0

    for s in states

    for a in actions
}

Q_B = {

    (s, a): 0

    for s in states

    for a in actions
}

# =========================================================
# Step 6: Choose Action Function
# =========================================================

def choose_action(Q, state):

    # Epsilon-Greedy Policy

    if random.random() < epsilon:

        return random.choice(actions)

    else:

        return max(
            actions,
            key=lambda a: Q[(state, a)]
        )

# =========================================================
# Step 7: Update Q-Value Function
# =========================================================

def update_q(Q, state, action, reward, next_state):

    max_future_q = max(
        Q[(next_state, a)]

        for a in actions
    )

    Q[(state, action)] += alpha * (

        reward +

        gamma * max_future_q -

        Q[(state, action)]
    )

# =========================================================
# Step 8: Initial State
# =========================================================

state = (COOPERATE, COOPERATE)

# =========================================================
# Step 9: Training Loop
# =========================================================

for episode in range(episodes):

    # Choose actions
    action_A = choose_action(Q_A, state)

    action_B = choose_action(Q_B, state)

    # Get rewards
    reward_A, reward_B = payoff[(action_A, action_B)]

    # Next state
    next_state = (action_A, action_B)

    # Update Q-Tables
    update_q(
        Q_A,
        state,
        action_A,
        reward_A,
        next_state
    )

    update_q(
        Q_B,
        state,
        action_B,
        reward_B,
        next_state
    )

    # Update current state
    state = next_state

# =========================================================
# Step 10: Display Learned Policy
# =========================================================

print("\n================================")

print("Learned Policy for Player A")

print("================================")

for s in states:

    best_action = max(
        actions,
        key=lambda a: Q_A[(s, a)]
    )

    action_name = (
        "Cooperate"
        if best_action == COOPERATE
        else "Defect"
    )

    print(f"State {s} -> {action_name}")

print("\n================================")

print("Learned Policy for Player B")

print("================================")

for s in states:

    best_action = max(
        actions,
        key=lambda a: Q_B[(s, a)]
    )

    action_name = (
        "Cooperate"
        if best_action == COOPERATE
        else "Defect"
    )

    print(f"State {s} -> {action_name}")

# =========================================================
# Step 11: Display Q-Values
# =========================================================

print("\n================================")

print("Sample Q-Values for Player A")

print("================================")

for key, value in list(Q_A.items())[:5]:

    print(f"{key} : {value:.4f}")

# =========================================================
# END OF PROGRAM
# =========================================================
```

# 7. HOW TO RUN THE PROGRAM

## METHOD 1 — Using Terminal

python program8_qlearning_game_theory.py

## METHOD 2 — Using Jupyter Notebook

jupyter notebook

Run cells using:

Shift + Enter

# 8. EXPECTED OUTPUT

================================
Learned Policy for Player A
================================

State (0, 0) -> Defect
State (0, 1) -> Defect
State (1, 0) -> Defect
State (1, 1) -> Defect

================================
Learned Policy for Player B
================================

State (0, 0) -> Defect
State (0, 1) -> Defect
State (1, 0) -> Defect
State (1, 1) -> Defect

Sample Q-values will also appear.

# 9. IMPORTANT CONCEPTS

## What is Game Theory?

Study of strategic interactions between players.

## What is Prisoner’s Dilemma?

A famous Game Theory problem involving cooperation and betrayal.

## What is Reinforcement Learning?

Learning through interaction and rewards.

## What is Q-Learning?

A model-free reinforcement learning algorithm.

## What is Q-Table?

A table storing Q-values for state-action pairs.

## What is Exploration?

Trying random actions to discover better rewards.

## What is Exploitation?

Choosing the best known action.

## What is Epsilon-Greedy Policy?

Balances exploration and exploitation.

# 10. COMMON ERRORS + FIXES

## ERROR 1

ModuleNotFoundError: No module named numpy

### Fix

pip install numpy

## ERROR 2

Program outputs different results each run

### Fix

This is normal because actions involve randomness.

Optional fixed seed:

random.seed(42)

## ERROR 3

Very slow execution

### Fix

Reduce episodes:

episodes = 1000

# 11. VIVA QUESTIONS WITH ANSWERS

Q1. What is Q-Learning?

A reinforcement learning algorithm used to learn optimal actions.

Q2. What is Prisoner’s Dilemma?

A Game Theory problem involving cooperation and defection.

Q3. What is reward in RL?

Feedback received after taking an action.

Q4. What is a state?

Current condition of the environment.

Q5. What is action?

Decision taken by the agent.

Q6. What is epsilon-greedy policy?

A strategy balancing exploration and exploitation.

Q7. What is discount factor?

Measures importance of future rewards.

Q8. What is learning rate?

Controls how quickly Q-values are updated.

# 12. CONCLUSION

Thus, Game Theory using Reinforcement Learning via Q-Learning was successfully implemented for the Two-Player Iterated Prisoner’s Dilemma problem.

# PROGRAM 7
## Simple Grid World Problem using Reinforcement Learning Environment

# 1. AIM

To design a custom 2D Grid World environment where an agent navigates from a start position to a goal while avoiding obstacles.

# 2. OBJECTIVE

- Understand reinforcement learning environment concepts
- Implement a Grid World problem
- Simulate agent movement
- Learn states, actions, rewards, and goals
- Understand environment interaction

# 3. REQUIREMENTS

## Software Required

- Python 3.10+
- Jupyter Notebook / VS Code / Google Colab

## Python Libraries

- random
- os
- time

(No external installation required)

# 4. INSTALLATION STEPS

## STEP 1 — Create Project Folder

Create folder:

DLRL_LAB_PROGRAM_7

## STEP 2 — Open Terminal Inside Folder

### Windows

cd DLRL_LAB_PROGRAM_7

### Linux/Mac

cd DLRL_LAB_PROGRAM_7

## STEP 3 — Create Virtual Environment (Optional)

python -m venv venv

Activate environment:

### Windows

venv\Scripts\activate

### Linux/Mac

source venv/bin/activate

## STEP 4 — Verify Python Installation

python --version

# 5. CREATE PROGRAM FILE

Create file:

program7_gridworld.py

# 6. COMPLETE CODE

```python
# =========================================================
# PROGRAM 7
# Simple Grid World Problem
# =========================================================

# Import Libraries
import random
import os
import time

# =========================================================
# Step 1: Create GridWorld Class
# =========================================================

class GridWorld:

    def __init__(
        self,
        rows=5,
        cols=5,
        start=(0, 0),
        goal=(4, 4),
        obstacles=[(1, 1), (2, 2), (3, 1)]
    ):

        self.rows = rows
        self.cols = cols

        self.start = start
        self.goal = goal

        self.obstacles = obstacles

        self.agent_pos = start

        self.actions = [
            'up',
            'down',
            'left',
            'right'
        ]

        self.reset()

    # =====================================================
    # Reset Environment
    # =====================================================

    def reset(self):

        self.agent_pos = self.start

        return self.agent_pos

    # =====================================================
    # Check Valid Position
    # =====================================================

    def is_valid(self, pos):

        r, c = pos

        return (
            0 <= r < self.rows and
            0 <= c < self.cols and
            pos not in self.obstacles
        )

    # =====================================================
    # Perform Action
    # =====================================================

    def step(self, action):

        r, c = self.agent_pos

        new_pos = self.agent_pos

        if action == 'up':
            new_pos = (r - 1, c)

        elif action == 'down':
            new_pos = (r + 1, c)

        elif action == 'left':
            new_pos = (r, c - 1)

        elif action == 'right':
            new_pos = (r, c + 1)

        # Move only if valid
        if self.is_valid(new_pos):
            self.agent_pos = new_pos

        # Reward System
        reward = 1 if self.agent_pos == self.goal else -0.1

        # Goal Check
        done = self.agent_pos == self.goal

        return self.agent_pos, reward, done

    # =====================================================
    # Display Grid
    # =====================================================

    def render(self):

        # Clear terminal
        os.system('cls' if os.name == 'nt' else 'clear')

        for r in range(self.rows):

            for c in range(self.cols):

                pos = (r, c)

                if pos == self.agent_pos:
                    print("A", end=" ")

                elif pos == self.goal:
                    print("G", end=" ")

                elif pos in self.obstacles:
                    print("#", end=" ")

                else:
                    print(".", end=" ")

            print()

        print()

# =========================================================
# Step 2: Create Environment
# =========================================================

env = GridWorld()

# =========================================================
# Step 3: Display Initial Grid
# =========================================================

env.render()

# =========================================================
# Step 4: Run Simulation
# =========================================================

for step in range(20):

    action = random.choice(env.actions)

    new_pos, reward, done = env.step(action)

    print(f"Step: {step + 1}")

    print(f"Action: {action}")

    print(f"New Position: {new_pos}")

    print(f"Reward: {reward}")

    print(f"Done: {done}")

    print()

    env.render()

    time.sleep(0.5)

    # Stop if goal reached
    if done:

        print("================================")

        print("Agent Reached the Goal!")

        print("================================")

        break

# =========================================================
# END OF PROGRAM
# =========================================================
```

# 7. HOW TO RUN THE PROGRAM

## METHOD 1 — Using Terminal

python program7_gridworld.py

## METHOD 2 — Using Jupyter Notebook

jupyter notebook

Run cells using:

Shift + Enter

# 8. EXPECTED OUTPUT

Initial Grid:

A . . . .
. # . . .
. . # . .
. # . . .
. . . . G

Step: 1
Action: right
New Position: (0, 1)
Reward: -0.1
Done: False

Grid updates continuously.

If goal is reached:

================================
Agent Reached the Goal!
================================

# 9. IMPORTANT CONCEPTS

## What is Grid World?

A simple reinforcement learning environment represented as a 2D grid.

## What is an Agent?

The entity that interacts with the environment.

## What is Environment?

The world where the agent performs actions.

## What is State?

Current position of the agent.

Example:

(2, 3)

## What is Action?

Movement performed by the agent.

Actions:
- up
- down
- left
- right

## What is Reward?

Feedback given to the agent.

Positive reward:
+1

Negative reward:
-0.1

## What is Goal State?

Target position the agent must reach.

# 10. COMMON ERRORS + FIXES

## ERROR 1

Terminal screen not clearing properly

### Fix

Remove:

os.system('cls' if os.name == 'nt' else 'clear')

## ERROR 2

Program running too fast

### Fix

Increase delay:

time.sleep(1)

## ERROR 3

Agent stuck near obstacles

### Fix

This is normal because actions are random.

# 11. VIVA QUESTIONS WITH ANSWERS

Q1. What is reinforcement learning?

A learning method where an agent learns by interacting with an environment.

Q2. What is Grid World?

A 2D environment used in reinforcement learning.

Q3. What is an agent?

An entity that performs actions.

Q4. What is a state?

Current condition or position of the agent.

Q5. What is reward?

Feedback received after performing an action.

Q6. What are obstacles?

Blocked positions that the agent cannot enter.

Q7. What is the goal state?

Final target position.

Q8. What type of learning is used here?

Reinforcement Learning.

# 12. CONCLUSION

Thus, the custom 2D Grid World environment was successfully implemented where the agent navigates from the start position to the goal while avoiding obstacles.

# Project Overview

Develop a 9x9 Go AI using Deep Reinforcement Learning.

The long-term goal is to implement an AlphaZero-style agent.

# Tech Stack

- Python 
- PyTorch
- NumPy
- uv for package management

# Architecture

Separate the project into the following components:

- Board: Go board representation and game rules.
- Environment: Reinforcement learning environment.
- Model: Policy and Value Neural Networks.
- Training: Reinforcement learning algorithms.
- Evaluation: Agent evaluation and self-play.

# Coding Convention

1. Use clear and descriptive variable names.
2. Use type hints whenever practical.
3. Follow PEP 8.
4. Keep functions and classes modular.
5. Add docstrings to important functions and classes.

# Development Rules

1. Explain the algorithm before implementing complex features.
2. Avoid unnecessary abstractions.
3. Preserve existing functionality when modifying code.
4. Do not introduce new dependencies without justification.
5. Do not modify unrelated files.

# Testing
1. Run relevant tests after modifying code.
2. Explain any failing tests.

# Learning Guidelines

This project is also intended for learning.

When implementing mathematical or reinforcement learning algorithms:

- Explain the mathematical intuition.
- Provide important equations.
- Explain implementation decisions.
- Distinguish between theoretical correctness and practical approximations.

# Train module
1.학습된 가중치로 자가대국을 했을때 흑과 백의 승률차이가 너무 크지 않은지 테스트할것
2.초반에 흑과 백이 패스를 너무 많이 하지 않는지 테스트할것

# Constraints

Do not commit or push without user permission.
Do not delete any existing change.
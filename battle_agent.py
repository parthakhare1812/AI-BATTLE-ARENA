import random
from collections import deque

import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim


class BattleNetwork(nn.Module):

    def __init__(self, state_size, action_size):

        super(BattleNetwork, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_size)
        )

    def forward(self, x):
        return self.network(x)


class BattleAgent:

    def __init__(self, state_size, action_size):

        self.state_size = state_size
        self.action_size = action_size

        self.memory = deque(maxlen=5000)

        self.gamma = 0.95

        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.01

        self.learning_rate = 0.001

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = BattleNetwork(
            state_size,
            action_size
        ).to(self.device)

        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate
        )

        self.criterion = nn.MSELoss()

    def remember(
        self,
        state,
        action,
        reward,
        next_state,
        done
    ):

        self.memory.append(
            (
                state,
                action,
                reward,
                next_state,
                done
            )
        )

    def act(self, state):

        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)

        state_tensor = torch.FloatTensor(
            state
        ).to(self.device)

        q_values = self.model(state_tensor)

        return torch.argmax(q_values).item()

    def replay(self, batch_size):

        if len(self.memory) < batch_size:
            return

        minibatch = random.sample(
            self.memory,
            batch_size
        )

        for (
            state,
            action,
            reward,
            next_state,
            done
        ) in minibatch:

            state_tensor = torch.FloatTensor(
                state
            ).to(self.device)

            next_state_tensor = torch.FloatTensor(
                next_state
            ).to(self.device)

            target = reward

            if not done:

                target += self.gamma * torch.max(
                    self.model(next_state_tensor)
                ).item()

            target_f = self.model(state_tensor)

            target_f[action] = target

            output = self.model(state_tensor)

            loss = self.criterion(output, target_f)

            self.optimizer.zero_grad()

            loss.backward()

            self.optimizer.step()

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
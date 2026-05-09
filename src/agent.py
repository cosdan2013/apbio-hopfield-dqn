import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from src.dqn_model import DQN
from src.replay_buffer import ReplayBuffer
from src.hopfield_memory import HopfieldMemory


class DQNAgent:
    def __init__(
        self,
        state_dim,
        action_dim,
        memory_capacity=500,
        lr=1e-3,
        hidden_dim=128,
    ):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.action_dim = action_dim
        self.gamma = 0.99
        self.lr = lr
        self.batch_size = 32

        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.05

        self.model = DQN(
            state_dim,
            action_dim,
            hidden_dim=hidden_dim
        ).to(self.device)

        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.lr
        )

        self.criterion = nn.MSELoss()

        self.replay_buffer = ReplayBuffer(10000)
        self.hopfield_memory = HopfieldMemory(memory_capacity)

        
        self.hopfield_retrievals = 0
        self.hopfield_episode_retrievals = 0  

    def select_action(self, state):

        if random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)

        state_tensor = torch.FloatTensor(state)\
            .unsqueeze(0)\
            .to(self.device)

        with torch.no_grad():
            q_values = self.model(state_tensor)

        return q_values.argmax().item()

    def store_transition(self, state, action, reward, next_state, done):

        self.replay_buffer.add(
            state,
            action,
            reward,
            next_state,
            done
        )

        self.hopfield_memory.add(
            state,
            action,
            reward,
            next_state,
            done
        )

    def train_step(self, query_state):

        if len(self.hopfield_memory) < self.batch_size:
            return

        batch = self.hopfield_memory.retrieve(
            query_state,
            self.batch_size
        )

        
        self.hopfield_retrievals += 1
        self.hopfield_episode_retrievals += 1

        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)

        current_q = self.model(states)\
            .gather(1, actions.unsqueeze(1))\
            .squeeze()

        with torch.no_grad():
            next_q = self.model(next_states).max(1)[0]

        target_q = rewards + self.gamma * next_q * (1 - dones)

        loss = self.criterion(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
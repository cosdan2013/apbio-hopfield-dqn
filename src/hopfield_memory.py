import numpy as np


class HopfieldMemory:
    def __init__(self, capacity=500):
        self.capacity = capacity
        self.memory = []

    def add(self, state, action, reward, next_state, done):
        transition = (
            state,
            action,
            reward,
            next_state,
            done
        )

        if len(self.memory) >= self.capacity:
            self.memory.pop(0)

        self.memory.append(transition)

    def retrieve(self, query_state, k=32):
        if len(self.memory) == 0:
            return []

        similarities = []

        for transition in self.memory:
            state = transition[0]

            similarity = -np.linalg.norm(query_state - state)

            similarities.append(similarity)

        indices = np.argsort(similarities)[-k:]

        selected = [self.memory[i] for i in indices]

        return selected

    def __len__(self):
        return len(self.memory)
import gymnasium as gym
import torch
import time

from src.dqn_model import DQN


env = gym.make("CartPole-v1", render_mode="human")

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n

model = DQN(state_dim, action_dim)

model.load_state_dict(
    torch.load("models/baseline/final_baseline.pth")
)

model.eval()

state, info = env.reset()

done = False

total_reward = 0

while not done:

    state_tensor = torch.FloatTensor(state).unsqueeze(0)

    with torch.no_grad():
        q_values = model(state_tensor)

    action = q_values.argmax().item()

    next_state, reward, terminated, truncated, info = env.step(action)

    done = terminated or truncated

    state = next_state

    total_reward += reward

    time.sleep(0.02)

print(f"\nReward final: {total_reward}")

env.close()
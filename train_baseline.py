import gymnasium as gym
import numpy as np
import pandas as pd
import random
import torch
import argparse
import time

from src.agent_baseline import BaselineDQNAgent


def train_baseline(
    seed=0,
    episodes=200,
    output_path="logs/training_log_baseline.csv"
):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = gym.make("CartPole-v1")

    env.reset(seed=seed)
    env.action_space.seed(seed)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = BaselineDQNAgent(state_dim, action_dim)

    results = []

    
    # COSTE COMPUTACIONAL
    
    start_time = time.time()

    for episode in range(episodes):

        state, info = env.reset()

        done = False
        total_reward = 0

        while not done:

            action = agent.select_action(state)

            next_state, reward, terminated, truncated, info = env.step(action)

            done = terminated or truncated

            agent.store_transition(
                state,
                action,
                reward,
                next_state,
                done
            )

            agent.train_step()

            state = next_state
            total_reward += reward

        results.append(total_reward)

        print(
            f"[Baseline] Seed {seed} | "
            f"Episode {episode + 1} | "
            f"Reward: {total_reward:.1f} | "
            f"Epsilon: {agent.epsilon:.3f}"
        )

    training_time = time.time() - start_time

    df = pd.DataFrame({
        "seed": seed,
        "episode": np.arange(1, episodes + 1),
        "reward": results,

        
        # COSTE COMPUTACIONAL
       
        "training_time": training_time
    })

    df.to_csv(output_path, index=False)

    torch.save(
        agent.model.state_dict(),
        output_path.replace(".csv", ".pth")
    )

    env.close()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=200)

    parser.add_argument(
        "--output",
        type=str,
        default="logs/training_log_baseline.csv"
    )

    args = parser.parse_args()

    train_baseline(
        seed=args.seed,
        episodes=args.episodes,
        output_path=args.output
    )
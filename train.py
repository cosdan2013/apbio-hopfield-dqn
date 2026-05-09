import gymnasium as gym
import numpy as np
import pandas as pd
import random
import torch
import argparse
import time

from src.agent import DQNAgent


def train_hybrid(
    seed=0,
    episodes=200,
    output_path="logs/training_log.csv",
    memory_capacity=500,
    lr=1e-3,
    hidden_dim=128
):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = gym.make("CartPole-v1")

    env.reset(seed=seed)
    env.action_space.seed(seed)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = DQNAgent(
        state_dim,
        action_dim,
        memory_capacity=memory_capacity,
        lr=lr,
        hidden_dim=hidden_dim
    )

    results = []
    memory_sizes = []
    retrieval_counts = []
    retrievals_episode = []

    
    # MÉTRICAS NUEVAS
    
    target_reward = 450
    reached_target = False
    episodes_to_target = -1

    
    # COSTE COMPUTACIONAL 
    
    hopfield_time = 0.0
    dqn_time = 0.0

    start_time = time.time()

    for episode in range(episodes):

        agent.hopfield_episode_retrievals = 0

        state, info = env.reset()

        done = False
        total_reward = 0

        while not done:

            
            # TIEMPO DQN (acción)
            
            t0 = time.time()
            action = agent.select_action(state)
            dqn_time += time.time() - t0

            next_state, reward, terminated, truncated, info = env.step(action)

            done = terminated or truncated

            
            # COSTE HOPFIELD (memoria)
            
            t0 = time.time()
            agent.store_transition(
                state,
                action,
                reward,
                next_state,
                done
            )
            agent.train_step(state)
            hopfield_time += time.time() - t0

            state = next_state
            total_reward += reward

        results.append(total_reward)

        memory_sizes.append(len(agent.hopfield_memory))
        retrieval_counts.append(agent.hopfield_retrievals)
        retrievals_episode.append(agent.hopfield_episode_retrievals)

        if not reached_target and total_reward >= target_reward:
            episodes_to_target = episode + 1
            reached_target = True

        print(
            f"[Hybrid] Seed {seed} | "
            f"Episode {episode + 1} | "
            f"Reward: {total_reward:.1f} | "
            f"Epsilon: {agent.epsilon:.3f}"
        )

    training_time = time.time() - start_time

    
    # CONVERGENCIA
    
    final_mean_reward = np.mean(results[-20:])

   
    # FRACCIÓN COSTE BIOINSPIRADO
    
    hopfield_fraction = hopfield_time / training_time
    dqn_fraction = dqn_time / training_time

    df = pd.DataFrame({
        "seed": seed,
        "episode": np.arange(1, episodes + 1),
        "reward": results,
        "memory_size": memory_sizes,
        "lr": lr,   
        "hopfield_retrievals": retrieval_counts,
        "hopfield_episode_retrievals": retrievals_episode,

        "training_time": training_time,
        "hopfield_time": hopfield_time,
        "dqn_time": dqn_time,
        "hopfield_fraction": hopfield_fraction,
        "dqn_fraction": dqn_fraction,

        "episodes_to_target": episodes_to_target,
        "final_mean_reward": final_mean_reward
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
    parser.add_argument("--memory_capacity", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden_dim", type=int, default=128)

    parser.add_argument(
        "--output",
        type=str,
        default="logs/training_log.csv"
    )

    args = parser.parse_args()

    train_hybrid(
        seed=args.seed,
        episodes=args.episodes,
        output_path=args.output,
        memory_capacity=args.memory_capacity,
        lr=args.lr,
        hidden_dim=args.hidden_dim
    )
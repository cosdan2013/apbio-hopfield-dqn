import pandas as pd
import matplotlib.pyplot as plt


learning_rates = [0.001, 0.0005, 0.0001]

final_rewards = []

for lr in learning_rates:

    df = pd.read_csv(f"logs/sweeps_lr/lr_{lr}.csv")

    final_mean = df["reward"].tail(20).mean()

    final_rewards.append(final_mean)

plt.figure(figsize=(8, 5))

plt.plot(
    learning_rates,
    final_rewards,
    marker="o",
    linewidth=2
)

plt.xscale("log")

plt.xlabel("Learning rate")
plt.ylabel("Reward medio final")

plt.title("Barrido de learning rate")

plt.grid(True)

plt.savefig(
    "figures/lr_sweep.png",
    dpi=300
)

plt.show()
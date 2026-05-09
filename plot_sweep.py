import pandas as pd
import matplotlib.pyplot as plt


capacities = [100, 300, 500]

final_rewards = []

for capacity in capacities:

    df = pd.read_csv(f"logs/sweeps/memory_{capacity}.csv")

    final_mean = df["reward"].tail(20).mean()

    final_rewards.append(final_mean)

plt.figure(figsize=(8, 5))

plt.plot(
    capacities,
    final_rewards,
    marker="o",
    linewidth=2
)

plt.xlabel("Capacidad memoria Hopfield")
plt.ylabel("Reward medio final")

plt.title("Barrido de hiperparámetro Hopfield")

plt.grid(True)

plt.savefig(
    "figures/hopfield_sweep.png",
    dpi=300
)

plt.show()
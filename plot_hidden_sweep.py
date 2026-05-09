import pandas as pd
import matplotlib.pyplot as plt


hidden_dims = [64, 128, 256]

final_rewards = []

for hidden_dim in hidden_dims:

    df = pd.read_csv(
        f"logs/sweeps_hidden/hidden_{hidden_dim}.csv"
    )

    final_mean = df["reward"].tail(20).mean()

    final_rewards.append(final_mean)

plt.figure(figsize=(8, 5))

plt.plot(
    hidden_dims,
    final_rewards,
    marker="o",
    linewidth=2
)

plt.xlabel("Hidden dimension")
plt.ylabel("Reward medio final")

plt.title("Barrido estructural de la red")

plt.grid(True)

plt.savefig(
    "figures/hidden_sweep.png",
    dpi=300
)

plt.show()
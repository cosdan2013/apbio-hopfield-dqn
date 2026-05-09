import pandas as pd
import matplotlib.pyplot as plt


df = pd.read_csv("logs/hybrid/hybrid_seed_0.csv")

plt.figure(figsize=(10, 5))

plt.plot(
    df["episode"],
    df["memory_size"],
    linewidth=2
)

plt.xlabel("Episodio")
plt.ylabel("Tamaño memoria Hopfield")

plt.title("Dinámica interna de la memoria Hopfield")

plt.grid(True)

plt.savefig(
    "figures/hopfield_memory_dynamics.png",
    dpi=300
)

plt.show()
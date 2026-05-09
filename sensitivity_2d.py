import pandas as pd
import matplotlib.pyplot as plt


# CARGA DIRECTA DEL DATASET 2D

df = pd.read_csv("logs/sweeps_2d/sensitivity_2d.csv")

print("\n===== DATA CARGADA =====")
print(df.head())


# TABLA 2D

table = df.pivot(
    index="memory_size",
    columns="lr",
    values="final_reward"
)

print("\n===== TABLA 2D =====")
print(table)


# HEATMAP

plt.figure(figsize=(6,5))

plt.imshow(table.values, aspect='auto')
plt.colorbar(label="Reward final (convergencia)")

plt.xticks(range(len(table.columns)), table.columns)
plt.yticks(range(len(table.index)), table.index)

plt.xlabel("Learning Rate (LR)")
plt.ylabel("Memory Size")
plt.title("Sensibilidad 2D del componente Hopfield")

plt.savefig("figures/sensitivity_2d.png", dpi=300, bbox_inches="tight")
plt.show()
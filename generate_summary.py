import pandas as pd
import numpy as np
import glob


def load_rewards(folder):

    files = sorted(glob.glob(f"{folder}/*.csv"))

    rewards = []

    for file in files:

        df = pd.read_csv(file)

        rewards.append(df["reward"].values)

    return np.array(rewards)


hybrid = load_rewards("logs/hybrid")
baseline = load_rewards("logs/baseline")


summary = {
    "Modelo": [],
    "Reward medio final": [],
    "Desviación estándar": [],
    "Máximo reward": [],
    "Mínimo reward": []
}


for name, data in [
    ("Hopfield + DQN", hybrid),
    ("Baseline DQN", baseline)
]:

    final_rewards = data[:, -20:].mean(axis=1)

    summary["Modelo"].append(name)

    summary["Reward medio final"].append(
        round(final_rewards.mean(), 2)
    )

    summary["Desviación estándar"].append(
        round(final_rewards.std(), 2)
    )

    summary["Máximo reward"].append(
        round(data.max(), 2)
    )

    summary["Mínimo reward"].append(
        round(data.min(), 2)
    )


summary_df = pd.DataFrame(summary)

print("\n=== TABLA RESUMEN ===\n")

print(summary_df)

summary_df.to_csv(
    "figures/final_summary_table.csv",
    index=False
)
import pandas as pd
import glob


def load_sweep(folder):

    files = glob.glob(f"{folder}/*.csv")

    rows = []

    for f in files:

        df = pd.read_csv(f)

        rows.append({
            "seed": df["seed"].iloc[0],
            "reward_mean": df["reward"].mean(),
            "reward_std": df["reward"].std(),
            "final_reward": df["reward"].iloc[-20:].mean()
        })

    return pd.DataFrame(rows)


def summarize(name, df):

    print(f"\n===== {name} =====")

    print(df.groupby("seed").mean(numeric_only=True))


# CARGA CORRECTA DE CARPETAS

mem = load_sweep("logs/sweeps")
lr = load_sweep("logs/sweeps_lr")
hidden = load_sweep("logs/sweeps_hidden")



# RESÚMENES

summarize("MEMORY SWEEP", mem)

summarize("LR SWEEP", lr)

summarize("HIDDEN SWEEP", hidden)
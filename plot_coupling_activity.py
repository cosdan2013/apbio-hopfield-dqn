import pandas as pd
import matplotlib.pyplot as plt
import glob
import numpy as np


files = glob.glob("logs/hybrid/*.csv")

dfs = []
for f in files:
    dfs.append(pd.read_csv(f))

df = pd.concat(dfs, ignore_index=True)


episodes = df["episode"].unique()
episodes.sort()



# MEDIA GLOBAL

mean = df.groupby("episode")["hopfield_episode_retrievals"].mean()




plt.figure(figsize=(8,5))

# líneas por seed
for seed in df["seed"].unique():
    sub = df[df["seed"] == seed]
    plt.plot(sub["episode"], sub["hopfield_episode_retrievals"],
             alpha=0.3, linewidth=1)

# media
plt.plot(mean.index, mean.values,
         color="red", linewidth=3, label="media")

plt.title("Actividad del acoplamiento Hopfield")
plt.xlabel("Episodio")
plt.ylabel("Retrievals por episodio")
plt.legend()
plt.grid()

plt.savefig("figures/hopfield_coupling_activity.png", dpi=300, bbox_inches="tight")
plt.show()
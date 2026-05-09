import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import glob
import os


# CARGA DE EXPERIMENTOS (HYBRID + BASELINE)

hybrid_files = sorted(glob.glob("logs/hybrid/*.csv"))
baseline_files = sorted(glob.glob("logs/baseline/*.csv"))


def load_group(files):

    rewards = []

    for file in files:
        df = pd.read_csv(file)
        rewards.append(df["reward"].values)

    rewards = np.array(rewards)

    mean = rewards.mean(axis=0)
    std = rewards.std(axis=0)

    return mean, std


hybrid_mean, hybrid_std = load_group(hybrid_files)
baseline_mean, baseline_std = load_group(baseline_files)

episodes = np.arange(1, len(hybrid_mean) + 1)


# MEDIA MÓVIL 

def moving_average(x, w=10):
    return np.convolve(x, np.ones(w)/w, mode='valid')


hybrid_smooth = moving_average(hybrid_mean, w=10)
baseline_smooth = moving_average(baseline_mean, w=10)

episodes_smooth = np.arange(1, len(hybrid_smooth) + 1)



# FIGURA PRINCIPAL: CURVAS DE APRENDIZAJE


plt.figure(figsize=(12, 6))

plt.plot(episodes, hybrid_mean, label="Hopfield + DQN (raw)", alpha=0.3)
plt.fill_between(
    episodes,
    hybrid_mean - hybrid_std,
    hybrid_mean + hybrid_std,
    alpha=0.15
)

plt.plot(episodes, baseline_mean, label="Baseline DQN (raw)", alpha=0.3)
plt.fill_between(
    episodes,
    baseline_mean - baseline_std,
    baseline_mean + baseline_std,
    alpha=0.15
)


plt.plot(episodes_smooth, hybrid_smooth, label="Hopfield + DQN (media móvil)", linewidth=2)
plt.plot(episodes_smooth, baseline_smooth, label="Baseline DQN (media móvil)", linewidth=2)

plt.xlabel("Episodio")
plt.ylabel("Reward")
plt.title("Curvas de aprendizaje (media ± std + media móvil)")
plt.legend()
plt.grid(True)

os.makedirs("figures", exist_ok=True)
plt.savefig("figures/final_comparison.png", dpi=300)
plt.show()



# LANZAR RESTO DE FIGURAS


scripts = [
    "plot_memory.py",
    "plot_sweep.py",
    "plot_lr_sweep.py",
    "plot_hidden_sweep.py",
    "plot_coupling_activity.py",
    "sensitivity_2d.py",
    "generate_summary.py"

]

for script in scripts:
    print(f"\nEjecutando {script}...\n")
    os.system(f"python {script}")

print("\n✔ Todas las figuras han sido regeneradas desde plot_results.py")
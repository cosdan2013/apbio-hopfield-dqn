import os
import pandas as pd

memory_sizes = [100, 300, 500]
lrs = [1e-4, 1e-3, 1e-2]

episodes = 200

os.makedirs("logs/sweeps_2d", exist_ok=True)

results = []

for m in memory_sizes:
    for lr in lrs:

        output_file = f"logs/sweeps_2d/temp.csv"

        print(f"\n=== Memory {m} | LR {lr} ===\n")

        os.system(
            f"python train.py "
            f"--seed 0 "
            f"--episodes {episodes} "
            f"--memory_capacity {m} "
            f"--lr {lr} "
            f"--output {output_file}"
        )

        # cargar SOLO resultado final
        df = pd.read_csv(output_file)

        final_reward = df["reward"].tail(20).mean()

        results.append({
            "memory_size": m,
            "lr": lr,
            "final_reward": final_reward
        })

# guardar dataset limpio 2D
pd.DataFrame(results).to_csv("logs/sweeps_2d/sensitivity_2d.csv", index=False)

print("\nBarrido 2D limpio completado.")
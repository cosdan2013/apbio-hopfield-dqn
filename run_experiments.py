import os


seeds = [0, 1, 2, 3, 4]

episodes = 200

os.makedirs("logs/hybrid", exist_ok=True)
os.makedirs("logs/baseline", exist_ok=True)

for seed in seeds:

    hybrid_output = f"logs/hybrid/hybrid_seed_{seed}.csv"

    baseline_output = f"logs/baseline/baseline_seed_{seed}.csv"

    print(f"\n========== SEED {seed} ==========\n")

    os.system(
        f"python train.py "
        f"--seed {seed} "
        f"--episodes {episodes} "
        f"--output {hybrid_output}"
    )

    os.system(
        f"python train_baseline.py "
        f"--seed {seed} "
        f"--episodes {episodes} "
        f"--output {baseline_output}"
    )

print("\nExperimentos completados.")
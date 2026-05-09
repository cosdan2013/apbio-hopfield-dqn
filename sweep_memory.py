import os


capacities = [100, 300, 500]

episodes = 200

os.makedirs("logs/sweeps", exist_ok=True)

for capacity in capacities:

    output_file = f"logs/sweeps/memory_{capacity}.csv"

    print(f"\n=== Memory Capacity: {capacity} ===\n")

    os.system(
        f"python train.py "
        f"--seed 0 "
        f"--episodes {episodes} "
        f"--memory_capacity {capacity} "
        f"--output {output_file}"
    )

print("\nBarrido completado.")

import os


learning_rates = [0.001, 0.0005, 0.0001]

episodes = 200

os.makedirs("logs/sweeps_lr", exist_ok=True)

for lr in learning_rates:

    output_file = f"logs/sweeps_lr/lr_{lr}.csv"

    print(f"\n=== Learning rate: {lr} ===\n")

    os.system(
        f"python train.py "
        f"--seed 0 "
        f"--episodes {episodes} "
        f"--memory_capacity 500 "
        f"--lr {lr} "
        f"--output {output_file}"
    )

print("\nBarrido de learning rate completado.")
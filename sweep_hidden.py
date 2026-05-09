import os


hidden_dims = [64, 128, 256]

episodes = 200

os.makedirs("logs/sweeps_hidden", exist_ok=True)

for hidden_dim in hidden_dims:

    output_file = f"logs/sweeps_hidden/hidden_{hidden_dim}.csv"

    print(f"\n=== Hidden dim: {hidden_dim} ===\n")

    os.system(
        f"python train.py "
        f"--seed 0 "
        f"--episodes {episodes} "
        f"--memory_capacity 500 "
        f"--lr 0.001 "
        f"--hidden_dim {hidden_dim} "
        f"--output {output_file}"
    )

print("\nBarrido de hidden_dim completado.")
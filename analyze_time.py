import glob
import pandas as pd
import numpy as np


# CARGA DE TIEMPOS

def load_times(folder):

    files = sorted(glob.glob(f"{folder}/*.csv"))

    times = []

    for file in files:

        df = pd.read_csv(file)
        times.append(df["training_time"].mean())

    return np.array(times)



# DATOS

hybrid_times = load_times("logs/hybrid")
baseline_times = load_times("logs/baseline")



# RESULTADOS

print("\n=== COSTE COMPUTACIONAL ===\n")

print("Hopfield + DQN")
print(f"Tiempo medio: {hybrid_times.mean():.2f} s")
print(f"Desviación:   {hybrid_times.std():.2f} s")

print("\nBaseline DQN")
print(f"Tiempo medio: {baseline_times.mean():.2f} s")
print(f"Desviación:   {baseline_times.std():.2f} s")



# SOBRECOSTE RELATIVO
relative = (
    (hybrid_times.mean() - baseline_times.mean())
    / baseline_times.mean()
)

print("\nSobrecoste relativo:")
print(f"{relative:.4f}")
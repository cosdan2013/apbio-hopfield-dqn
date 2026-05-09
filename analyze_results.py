import glob
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind


# CARGA DE EXPERIMENTOS

def load_runs(folder):
    files = sorted(glob.glob(f"{folder}/*.csv"))

    runs = []
    for f in files:
        df = pd.read_csv(f)
        runs.append(df["reward"].values)

    return np.array(runs)



# CONVERGENCIA (últimos episodios)

def convergence_score(runs, last_pct=0.1):
    k = max(1, int(runs.shape[1] * last_pct))
    return runs[:, -k:].mean(axis=1)



# EFICIENCIA MUESTRAL

def sample_efficiency(runs, threshold=450):
    efficiencies = []

    for r in runs:
        idx = np.where(r >= threshold)[0]

        if len(idx) > 0:
            efficiencies.append(idx[0] + 1)
        else:
            efficiencies.append(len(r))

    return np.array(efficiencies)



# ESTABILIDAD (variabilidad por episodio)

def stability(runs):
    return runs.std(axis=1)


# TEST ESTADÍSTICO (Welch t-test)

def stats_test(hybrid, baseline):
    return ttest_ind(hybrid, baseline, equal_var=False)


# MAIN

hybrid = load_runs("logs/hybrid")
baseline = load_runs("logs/baseline")

# Métricas
hyb_conv = convergence_score(hybrid)
base_conv = convergence_score(baseline)

hyb_eff = sample_efficiency(hybrid)
base_eff = sample_efficiency(baseline)

hyb_stab = stability(hybrid)
base_stab = stability(baseline)

# Estadística
t_stat, p_value = stats_test(hyb_conv, base_conv)

# RESULTADOS

print("\n================ RESULTADOS ================\n")

# Convergencia
print("CONVERGENCIA (últimos episodios):")
print(f"Hybrid:   {hyb_conv.mean():.2f} ± {hyb_conv.std():.2f}")
print(f"Baseline: {base_conv.mean():.2f} ± {base_conv.std():.2f}")

# Eficiencia muestral
print("\nEFICIENCIA MUESTRAL (episodios hasta objetivo):")
print(f"Hybrid:   {hyb_eff.mean():.1f}")
print(f"Baseline: {base_eff.mean():.1f}")

# Estabilidad
print("\nESTABILIDAD (variabilidad del reward):")
print(f"Hybrid:   {hyb_stab.mean():.2f}")
print(f"Baseline: {base_stab.mean():.2f}")

# Significancia
print("\nSIGNIFICANCIA ESTADÍSTICA (Welch t-test):")
print(f"t = {t_stat:.3f}, p = {p_value:.5f}")

# Mejora relativa
relative_improvement = (hyb_conv.mean() - base_conv.mean()) / abs(base_conv.mean())

print("\nMEJORA RELATIVA:")
print(f"{relative_improvement:.4f}")

print("\n===========================================\n")
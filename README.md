# Sistema Híbrido Bioinspirado: Hopfield + DQN

Proyecto de Aprendizaje Automático Bioinspirado (APBIO, Universidad de Vigo).

Este proyecto implementa un sistema híbrido de aprendizaje por refuerzo que combina:

- Deep Q-Network (DQN)
- Memoria asociativa Hopfield como replay bioinspirado

El sistema híbrido se compara frente a una línea base DQN estándar en el entorno `CartPole-v1` de Gymnasium.

El componente Hopfield reemplaza el replay uniforme tradicional mediante recuperación asociativa basada en similitud de estados.

---

# Instalación

## Requisitos

- Python 3.9+
- pip

## Instalación de dependencias

```bash
pip install -r requirements.txt
```

Dependencias principales:

- PyTorch
- Gymnasium
- NumPy
- Pandas
- Matplotlib
- SciPy

---

# Reproducir experimento principal

## Ejecutar entrenamiento completo

```bash
python run_experiments.py
```

Este script ejecuta:

- Sistema híbrido Hopfield + DQN
- Línea base DQN
- 5 semillas aleatorias independientes (`0–4`)

Los resultados se guardan automáticamente en:

- `logs/`
- `models/`

---

# Generar todas las figuras

```bash
python plot_results.py
```

Este script regenera automáticamente todas las figuras del proyecto a partir de los logs experimentales.

Las figuras se guardan en:


`figures/`


Incluye:

- Curvas de aprendizaje
- Comparación híbrido vs baseline
- Barridos de hiperparámetros
- Sensibilidad 2D
- Dinámica interna Hopfield
- Actividad del acoplamiento bioinspirado

---

# Salida esperada

Durante el entrenamiento aparecerán mensajes similares a:

```text
[Hybrid] Seed 0 | Episode 120 | Reward: 250.0 | Epsilon: 0.547
[Baseline] Seed 0 | Episode 120 | Reward: 110.0 | Epsilon: 0.547
...
```

Tras finalizar:

- se generarán archivos `.csv` con logs experimentales
- modelos `.pth`
- figuras `.png`

El sistema híbrido suele mostrar:

- mayor eficiencia muestral
- mejor convergencia
- mayor reutilización de experiencias relevantes mediante memoria Hopfield

---

# Tiempo de ejecución aproximado

En un portátil estándar CPU:

| Proceso              | Tiempo aproximado |
|----------------------|-------------------|
| `run_experiments.py` | 15–20 minutos     |
| `plot_results.py`    | menos de 1 minuto |

El tiempo puede variar según CPU/GPU.

---

# Estructura del proyecto


src/        -> implementación de agentes y memoria Hopfield
logs/       -> resultados experimentales
models/     -> modelos entrenados
figures/    -> figuras generadas automáticamente


---

# Reproducibilidad completa

Ejecutar:

```bash
python run_experiments.py
python plot_results.py
```

Con estos dos comandos se reproduce el pipeline experimental completo.
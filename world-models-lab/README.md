# World Models Lab (VAE + RSSM + Animated Demos)

This repo is a **hands-on, educational World Models project**:

- A **detailed tutorial** (history + concepts + how it works)
- Python code for:
  - a **VAE** (encode images → latent `z`)
  - a simple **RSSM-style** latent dynamics model (Dreamer-like basics)
  - dataset collection/loading (CarRacing if available, plus a synthetic 2D world)
  - exporting latent trajectories for a **browser visualization**
- An **interactive HTML/JS demo** with animations:
  - latent space points and trajectories
  - side-by-side **ground-truth vs predicted** rollouts

## 0) Quickstart (synthetic 2D world)

The synthetic dataset requires only `numpy` + `torch` + `matplotlib`.

```bash
cd world-models-lab
python -m venv .venv
source .venv/bin/activate
pip install -e .

# Train a VAE on synthetic frames
python scripts/train_vae.py --dataset synthetic --steps 3000

# Train a latent dynamics model (RSSM-ish) on the same dataset
python scripts/train_rssm.py --dataset synthetic --steps 3000

# Export latents and predictions for the web demo
python scripts/export_web_data.py --dataset synthetic --num_sequences 16

# Open the demo
python -m http.server 8000 --directory web
# visit http://localhost:8000
```

## 1) CarRacing (OpenAI Gym / Gymnasium)

CarRacing is optional because the Box2D dependency can be finicky.

```bash
cd world-models-lab
pip install -e ".[car_racing]"

# Collect short rollouts from the environment into .npz
python scripts/collect_carracing.py --episodes 10 --out data/carracing_rollouts.npz

# Train VAE + RSSM on those rollouts
python scripts/train_vae.py --dataset carracing --data data/carracing_rollouts.npz --steps 20000
python scripts/train_rssm.py --dataset carracing --data data/carracing_rollouts.npz --steps 30000

# Export and visualize in web
python scripts/export_web_data.py --dataset carracing --data data/carracing_rollouts.npz
python -m http.server 8000 --directory web
```

## 2) DeepMind Lab (status)

DeepMind Lab is not bundled here; it typically requires a custom build.
This repo includes a **loader stub + guidance** in `docs/datasets.md`.

## Repo layout

- `wm/` – library code (datasets, models, training helpers)
- `scripts/` – runnable entry points (train, collect data, export web JSON)
- `web/` – animated HTML/JS demo (Canvas)
- `docs/` – longer-form tutorial notes

## What are “World Models”?

World Models (popularized by **David Ha & Jürgen Schmidhuber, 2018**) are systems that learn:

1. **A compact representation** of observations (often with a **VAE**): `x → z`
2. **A dynamics model** in latent space (often an **RNN**): `z_t, a_t → z_{t+1}` (or a stochastic variant)
3. (Optionally) a **controller/policy** that acts inside the learned model ("dreaming")

The key idea: instead of predicting future pixels directly, learn a *latent state* that is easier
(and cheaper) to predict, then use that latent to plan/control.

### Historical lineage (high level)

- **Predictive coding / forward models** in control: long-standing idea in robotics and neuroscience.
- **Latent-variable sequence models** (e.g., variational RNNs): handle uncertainty via stochastic latent states.
- **World Models (2018)**: VAE + MDN-RNN dynamics + tiny controller, demonstrated on CarRacing.
- **PlaNet / Dreamer / DreamerV2/V3**: modern successors using **RSSM** (Recurrent State Space Models)
  and training from pixels with imagined rollouts.

### The pieces in this repo

- `VAE`: encodes frames into a latent vector `z`.
- `RSSM (basic)`: keeps a deterministic hidden state + a stochastic latent state. Trained to predict
  next latents and (optionally) reconstruct observations.
- A browser demo that shows:
  - the **latent points** (2D projection)
  - **true trajectories** in latent space
  - **predicted rollouts** from the learned dynamics

## Notes

- The goal is educational clarity over SOTA performance.
- The RSSM implementation is intentionally “Dreamer-like, but simplified”.


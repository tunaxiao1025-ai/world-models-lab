# Tutorial: World Models

This tutorial accompanies the code in `wm/` and the animated browser demo in `web/`.

## 1. What is a World Model?

A **world model** is a learned internal simulator.

Given a stream of observations `x_t` (e.g., images) and actions `a_t`, a world model tries to learn:

- a **state** `s_t` (often latent) that summarizes the past
- a **transition** model: `p(s_{t+1} | s_t, a_t)`
- a way to decode/relate the state back to observations: `p(x_t | s_t)`

If we can sample plausible futures from `p(s_{t+1}|...)`, then we can:

- do planning by “imagining” action sequences
- train policies on imagined rollouts (model-based RL)
- build systems that understand dynamics and uncertainty

## 2. Why latent space?

Predicting pixels is hard:

- high-dimensional
- multi-modal uncertainty (many possible futures)
- irrelevant detail (background textures) that doesn't matter for control

A latent state `z` can compress observations into the “what matters for predicting the future”.

In this repo:

- a **VAE** learns `x -> z`
- a **dynamics model** learns `z_t, a_t -> z_{t+1}` (or distribution over it)

## 3. The 2018 “World Models” paper (Ha & Schmidhuber)

The well-known 2018 recipe:

1. **VAE** encodes each frame into a latent vector `z`
2. **MDN-RNN** learns a mixture density model of `z_{t+1}` given `(z_t, a_t)`
3. A tiny **controller** chooses actions from `(z_t, h_t)`

It worked surprisingly well in CarRacing.

This repo keeps the spirit, but focuses on clarity:

- we use a VAE and a simple recurrent dynamics model
- we show how an RSSM-style model extends this idea to stochastic state

## 4. RSSM: Recurrent State Space Models (Dreamer lineage)

An RSSM typically has:

- a **deterministic hidden state** `h_t` updated by an RNN
- a **stochastic state** `z_t` sampled from a learned distribution

Two distributions are important:

- **prior**: `p(z_t | h_t)` — what the dynamics believes before seeing the next observation
- **posterior**: `q(z_t | h_t, x_t)` — updated using the observation

Training minimizes a variational objective:

- reconstruction loss (decode to observation)
- KL divergence between posterior and prior

Why this is helpful:

- stochastic `z_t` captures uncertainty / multi-modality
- deterministic `h_t` carries longer temporal context

## 5. What you will see in the web demo

After you run `scripts/export_web_data.py`, the demo loads JSON and animates:

- **latent points** for each timestep
- a moving “cursor” along the true trajectory
- a predicted rollout starting from some prefix

Even with a toy dataset, this gives the “feel” of a world model:

- compress → predict → decode


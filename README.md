# MRS.Q (ICML 2026) — Interactive Project Page & Causal Reproduction Companion

An interactive academic **Project Page** and supplementary causal study for the **ICML 2026** paper:

> **The Surprising Difficulty of Search in Model-Based Reinforcement Learning**
> Wei-Di Chang\*, Mikael Henaff, Brandon Amos, Gregory Dudek, and Scott Fujimoto\* (Meta FAIR & McGill University)

- **Original Paper (arXiv)**: https://arxiv.org/abs/2601.21306
- **Proceedings (ICML 2026)**: Proceedings of the 43rd International Conference on Machine Learning (PMLR Vol. 306, pp. 12685–12717)
- **Official Code Repository**: https://github.com/facebookresearch/MRSQ

## Highlights

1. **Original Vector Architecture & Mechanism Diagrams (`assets/diagrams/`)**:
   - `fig1_mrsq_architecture.svg`: Complete end-to-end MRS.Q pipeline diagram with animated SVG dataflow pulses (SEM product-simplex world model + online short-horizon MPPI + off-policy LAP replay with dual-site $K=10$ pessimistic minimization).
   - `fig2_distribution_shift_loop.svg`: Four-paradigm comparison contrasting MR.Q, MR.Q + Naive MPC, Policy-Alignment MBRL (BMPC/BOOM), and MRS.Q across action-value landscapes.
   - `fig3_sem_simplex_geometry.svg`: Norm-bound proof for $\Delta_7^{64}$ Simplicial Embeddings, 65-bin Two-Hot Symexp reward encoding, and hard-rounded terminal masking.
2. **Three Real-Time Interactive Browser Laboratories (`js/app.js`)**:
   - **Lab 1**: Absorbing N-Chain analytical decay curve & 140-particle Monte-Carlo rollout simulator.
   - **Lab 2**: Real-time 6-iteration MPPI × $K$-Critic ensemble value-surface solver with tunable ensemble size $K \in [1, 20]$, aggregation operator (`Full Min / Pair Min / Mean`), search budget $N$, and OOD epistemic noise.
   - **Lab 3**: Official **61-task × 10-seed** learning curve explorer across MuJoCo Gym, DMC, HumanoidBench-No-Hand, and HumanoidBench-Hand, plus aggregate and ablation tables.
3. **Three H.264 Simulation & Planning Showcase Videos (`assets/videos/`)**:
   - `video1_balance_cliff_rollout.mp4`: Synchronized 3-policy continuous-control balance-cliff rollout (MR.Q vs. MR.Q + Naive MPC crashing at step 16 vs. MRS.Q $K=10$ high-speed zero-fall balance).
   - `video2_mppi_value_surface_evolution.mp4`: Animated 6-iteration MPPI Gaussian proposal convergence on trained 20-head PyTorch value surfaces ($K=2$ hijacked by OOD cliff spike vs. $K=10$ locking the true optimum).
   - `video3_sem_latent_simplex_rollout.mp4`: Multi-step open-loop rollout trajectories inside the $\Delta_{G-1}$ simplex vs. unbounded latent drift.
4. **Three Supplementary PyTorch Causal Experiments**:
   - **Exp A (Oracle Physics Causal Decoupling)**: Replaces the learned world model with a zero-error true physics simulator (`DynMSE = 0.000000`), demonstrating that $K=2$ MPC still suffers severe overestimation and crashes while `MRS.Q (K=10)` achieves zero falls and the highest return.
   - **Exp B (Winner's Curse $K \times N$ Phase Transition)**: Reveals search-budget inversion under small ensembles ($K \le 3$) where larger sampling budgets $N$ degrade true return.
   - **Exp C (SEM Multi-Step Stability & Official Source Code Audit)**: Measures multi-step latent norm drift and downstream value distortion, alongside two edge-case code audit findings in `facebookresearch/MRSQ`.

## Local Preview & GitHub Pages Deployment

### Local Preview
Double-click `index.html` directly (all verified datasets are bundled in `js/data.js` with zero CORS issues), or run a local static server:
```bash
python -m http.server 8080
# Open http://localhost:8080
```

### GitHub Pages Deployment
1. Create a public GitHub repository (e.g., `MRSQ-ICML2026-ProjectPage`).
2. Push this directory's contents to the `main` branch:
   ```bash
   git init
   git add .
   git commit -m "Deploy MRS.Q ICML 2026 Interactive Project Page"
   git branch -M main
   git remote add origin https://github.com/<your-username>/MRSQ-ICML2026-ProjectPage.git
   git push -u origin main
   ```
3. Under **Settings → Pages → Build and deployment → Source**, select **GitHub Actions** (using `.github/workflows/deploy.yml`). Your site will be live in ~30 seconds at `https://<your-username>.github.io/MRSQ-ICML2026-ProjectPage/`.

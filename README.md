# Warm-Started QAOA with XY Mixers for TSP

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![Qiskit](https://img.shields.io/badge/Qiskit-1.0%2B-purple)](https://qiskit.org/)
[![arXiv](https://img.shields.io/badge/arXiv-2504.19934-red.svg)](https://arxiv.org/abs/2504.19934)

A compact implementation of **QAOA for TSP** that combines an **XY mixer** (one-hot, fixed Hamming weight per city block) with **warm-starting via Goemans–Williamson (GW)** on a TSP→MaxCut reduction. Encodings, mixers, and optimization are built on Qiskit.

---

## 🚀 Quick Start

```bash
# Clone & setup
git clone https://github.com/rscarmo/XY-Warm.git
cd XY-Warm

python -m venv .venv
# Linux/Mac
source .venv/bin/activate
# Windows
.\.venv\Scripts\activate

pip install -r requirements.txt
```

## ▶️ Run

```bash
python main.py
```
- Generates 5-city TSP instances, builds the QUBO, converts to Ising, prepares the **XY** or **warm-started XY** initial state, and optimizes with a classical solver (e.g., COBYLA) using Aer simulators.

Key knobs (see `main.py` / `qaoa_tsp.py`):
```python
num_nodes = 5          # cities
p = 1                  # QAOA depth (e.g., 1..3)
epsilon = 0.25         # GW relaxation factor for warm-start
optimizer = "COBYLA"   # classical optimizer
shots = 1000           # sampler shots
```

## 📁 Project Structure

```
├── main.py               # Experiments (XY and warm-started XY in one place)
├── qaoa_tsp.py           # QUBO for TSP, XY mixer & warm-start machinery, QAOA loop
├── qubo_to_maxcut.py     # TSP(QUBO) → MaxCut utilities (for GW warm-start)
├── graph_tsp.py          # TSP instances / plotting helpers
├── config.py             # Backend/config flags (local sim vs IBM Runtime)
└── requirements.txt      # Dependencies
```

## 📊 Results (from our preprint)

All experiments use **5-city TSP (16 qubits)**, **p ≤ 3**, **10 random graphs** (uniform weights), **5 random seeds** per graph, optimizer **COBYLA**, **Aer** statevector + **SamplerV2** with `shots=1000`, and **GW with ε = 0.25**.

- **Warm-started XY**: peaks at **28.1%** Percentage of True Solutions at **p = 2**, and the optimal tour is **consistently ranked Top‑3** among sampled bitstrings across depths.
- **Pure warm‑start (X mixer)**: **0.5%** max Percentage of True Solutions at **p = 3**.
- **Pure XY**: lower success rates and more variable ranking than warm‑started XY.

> Source: *Warm-Starting QAOA with XY Mixers: A Novel Approach for Quantum‑Enhanced Vehicle Routing Optimization*, arXiv:2504.19934 (Apr 2025). See Fig. 2 and Sec. V‑B for the metrics “Percentage of True Solutions” and “Sampling Rank”.

## 📚 Reference

If you use this repository, please cite our preprint:

```bibtex
@article{carmo2025wsxy_tsp,
  title   = {Warm-Starting QAOA with XY Mixers: A Novel Approach for Quantum-Enhanced Vehicle Routing Optimization},
  author  = {Rafael Sim{\~o}es do Carmo and Marcos C. S. Santana and Felipe F. Fanchini and Victor Hugo C. de Albuquerque and Jo{\~a}o Paulo Papa},
  journal = {arXiv preprint},
  eprint  = {2504.19934},
  year    = {2025},
  url     = {https://arxiv.org/abs/2504.19934}
}
```

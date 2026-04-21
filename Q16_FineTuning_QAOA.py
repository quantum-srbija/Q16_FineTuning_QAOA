#!/usr/bin/env python3
"""
Q16 Fine-Tuning — tehnika: QAOA (Quantum Approximate Optimization Algorithm)
(Farhi-Goldstone-Gutmann, 2014). Čisto kvantno: bez klasičnog optimizera,
bez gradijenata, bez hibrida.

Koncept (training/optimization kao alternacija dva Hamiltonijana):
  - Cost Hamiltonian H_P — dijagonalan u računskoj bazi, enkodira CSV statistiku:
        c_k = -log( max(|ψ_CSV[k]|², ε) )
        H_P = Σ_k c_k |k⟩⟨k|
     (niska cena = visoka verovatnoća iz CSV amp-a).
  - Mixer Hamiltonian H_M = Σ_j X_j.
  - Početno stanje: |+⟩^⊗nq = H^⊗nq |0⟩.
  - p QAOA slojeva, deterministički linear-ramp parametri (bez klas. optimizera):
        γ_l = γ_scale · π · (l + 1) / (2p),       l = 0..p-1
        β_l = β_scale · π · (p - l) / (4p)
  - Sloj: e^{-i γ_l H_P} · e^{-i β_l H_M}.
     · e^{-i γ_l H_P} = Diagonal( exp(-i γ_l · c) )
     · e^{-i β_l H_M} = Π_j RX(2 β_l) na qubit j
  - Egzaktan Statevector → |ψ|² → bias_39 → NEXT (TOP-7).

„Fine-tuning“ ovde = iterativno oštrenje početnog uniformnog stanja prema
CSV cost-surface-u kroz p slojeva. Nema gradient descent-a — parametri su
deterministički linear-ramp (Trotter-inspirisano).

Sve deterministički: seed=39; c_k iz CELOG CSV-a.
Deterministička grid-optimizacija (nq, p, γ_scale, β_scale) po cos(bias_39, freq_csv).

Okruženje: Python 3.11.13, qiskit 1.4.4, qiskit-machine-learning 0.8.3, macOS M1 (vidi README.md).
"""

from __future__ import annotations

import csv
import random
import warnings
from pathlib import Path
from typing import List, Tuple

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
try:
    from scipy.sparse import SparseEfficiencyWarning

    warnings.filterwarnings("ignore", category=SparseEfficiencyWarning)
except ImportError:
    pass

from qiskit import QuantumCircuit
from qiskit.circuit.library import Diagonal
from qiskit.quantum_info import Statevector

# =========================
# Seed
# =========================
SEED = 39
np.random.seed(SEED)
random.seed(SEED)
try:
    from qiskit_machine_learning.utils import algorithm_globals

    algorithm_globals.random_seed = SEED
except ImportError:
    pass

# =========================
# Konfiguracija
# =========================
CSV_PATH = Path("/Users/4c/Desktop/GHQ/data/loto7hh_4600_k31.csv")
N_NUMBERS = 7
N_MAX = 39
EPS_COST = 1e-6

GRID_NQ = (5, 6)
GRID_P = (1, 2, 3)
GRID_GAMMA = (0.5, 1.0, 2.0)
GRID_BETA = (0.5, 1.0, 2.0)


# =========================
# CSV
# =========================
def load_rows(path: Path) -> np.ndarray:
    rows: List[List[int]] = []
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        header = next(r)
        if not header or "Num1" not in header[0]:
            f.seek(0)
            r = csv.reader(f)
            next(r, None)
        for row in r:
            if not row or row[0].strip() == "Num1":
                continue
            rows.append([int(row[i]) for i in range(N_NUMBERS)])
    return np.array(rows, dtype=int)


def freq_vector(H: np.ndarray) -> np.ndarray:
    c = np.zeros(N_MAX, dtype=np.float64)
    for v in H.ravel():
        if 1 <= v <= N_MAX:
            c[int(v) - 1] += 1.0
    return c


def amp_from_freq(f: np.ndarray, nq: int) -> np.ndarray:
    dim = 2 ** nq
    edges = np.linspace(0, N_MAX, dim + 1, dtype=int)
    amp = np.array(
        [float(f[edges[i] : edges[i + 1]].mean()) if edges[i + 1] > edges[i] else 0.0 for i in range(dim)],
        dtype=np.float64,
    )
    amp = np.maximum(amp, 0.0)
    n2 = float(np.linalg.norm(amp))
    if n2 < 1e-18:
        amp = np.ones(dim, dtype=np.float64) / np.sqrt(dim)
    else:
        amp = amp / n2
    return amp


# =========================
# Cost vektor c_k = −log(|ψ_CSV[k]|²) iz CELOG CSV-a
# =========================
def cost_vector(H: np.ndarray, nq: int, eps: float = EPS_COST) -> np.ndarray:
    amp_csv = amp_from_freq(freq_vector(H), nq)
    p = np.maximum(amp_csv ** 2, float(eps))
    return -np.log(p).astype(np.float64)


# =========================
# QAOA kolo — linear-ramp γ, β
# =========================
def qaoa_schedule(p: int, gamma_scale: float, beta_scale: float) -> Tuple[np.ndarray, np.ndarray]:
    gammas = np.array(
        [float(gamma_scale) * np.pi * (l + 1) / (2.0 * p) for l in range(p)],
        dtype=np.float64,
    )
    betas = np.array(
        [float(beta_scale) * np.pi * (p - l) / (4.0 * p) for l in range(p)],
        dtype=np.float64,
    )
    return gammas, betas


def build_qaoa_state(nq: int, c: np.ndarray, p: int, gamma_scale: float, beta_scale: float) -> Statevector:
    qc = QuantumCircuit(nq, name="qaoa")
    qc.h(range(nq))

    gammas, betas = qaoa_schedule(p, gamma_scale, beta_scale)
    for l in range(p):
        phases = np.exp(-1j * float(gammas[l]) * c).tolist()
        qc.append(Diagonal(phases), range(nq))
        for j in range(nq):
            qc.rx(2.0 * float(betas[l]), j)

    return Statevector(qc)


def qaoa_state_probs(H: np.ndarray, nq: int, p: int, gamma_scale: float, beta_scale: float) -> np.ndarray:
    c = cost_vector(H, nq)
    sv = build_qaoa_state(nq, c, p, gamma_scale, beta_scale)
    probs = np.abs(sv.data) ** 2
    s = float(probs.sum())
    return probs / s if s > 0 else probs


# =========================
# Readout
# =========================
def bias_39(probs: np.ndarray, n_max: int = N_MAX) -> np.ndarray:
    b = np.zeros(n_max, dtype=np.float64)
    for idx, p in enumerate(probs):
        b[idx % n_max] += float(p)
    s = float(b.sum())
    return b / s if s > 0 else b


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-18 or nb < 1e-18:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def pick_next_combination(probs: np.ndarray, k: int = N_NUMBERS, n_max: int = N_MAX) -> Tuple[int, ...]:
    b = bias_39(probs, n_max)
    order = np.argsort(-b, kind="stable")
    return tuple(sorted(int(o + 1) for o in order[:k]))


# =========================
# Determ. grid-optimizacija (nq, p, γ_scale, β_scale)
# =========================
def optimize_hparams(H: np.ndarray):
    f_csv = freq_vector(H)
    s = float(f_csv.sum())
    f_csv_n = f_csv / s if s > 0 else np.ones(N_MAX) / N_MAX
    best = None
    for nq in GRID_NQ:
        for p in GRID_P:
            for gs in GRID_GAMMA:
                for bs in GRID_BETA:
                    try:
                        pr = qaoa_state_probs(H, nq, p, float(gs), float(bs))
                        bi = bias_39(pr)
                        score = cosine(bi, f_csv_n)
                    except Exception:
                        continue
                    key = (score, -nq, -p, -float(gs), -float(bs))
                    if best is None or key > best[0]:
                        best = (
                            key,
                            dict(nq=nq, p=p, gamma_scale=float(gs), beta_scale=float(bs), score=float(score)),
                        )
    return best[1] if best else None


def main() -> int:
    H = load_rows(CSV_PATH)
    if H.shape[0] < 1:
        print("premalo redova")
        return 1

    print("Q16 Fine-Tuning (QAOA — linear-ramp, bez klas. optimizera): CSV:", CSV_PATH)
    print("redova:", H.shape[0], "| seed:", SEED)

    best = optimize_hparams(H)
    if best is None:
        print("grid optimizacija nije uspela")
        return 2
    print(
        "BEST hparam:",
        "nq=", best["nq"],
        "| p (slojeva):", best["p"],
        "| γ_scale:", best["gamma_scale"],
        "| β_scale:", best["beta_scale"],
        "| cos(bias, freq_csv):", round(float(best["score"]), 6),
    )

    pr = qaoa_state_probs(H, best["nq"], best["p"], best["gamma_scale"], best["beta_scale"])
    pred = pick_next_combination(pr)
    print("predikcija NEXT:", pred)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



"""
Q16 Fine-Tuning (QAOA — linear-ramp, bez klas. optimizera): CSV: /data/loto7hh_4600_k31.csv
redova: 4600 | seed: 39
BEST hparam: nq= 6 | p (slojeva): 1 | γ_scale: 0.5 | β_scale: 2.0 | cos(bias, freq_csv): 0.957789
predikcija NEXT: (4, 6, 12, 15, 17, 19, 22)
"""



"""
Q16_FineTuning_QAOA.py — tehnika: QAOA kao čisto-kvantni fine-tuning / optimization.

Kolo (nq qubit-a, p slojeva):
  |+⟩^⊗nq  →  po sloju l:  e^{-i γ_l H_P}  ·  e^{-i β_l H_M}.
  H_P = Σ_k c_k |k⟩⟨k|,  c_k = -log(|ψ_CSV[k]|²)
  H_M = Σ_j X_j
  e^{-i γ_l H_P} = Diagonal(exp(-i γ_l · c))
  e^{-i β_l H_M} = Π_j RX(2 β_l)
Parametri deterministički (linear ramp):
  γ_l = γ_scale · π · (l+1) / (2p)
  β_l = β_scale · π · (p-l) / (4p)

Tehnike:
QAOA kao training-free optimizaciona shema (Farhi-Goldstone-Gutmann, 2014).
Cost Hamiltonian iz CSV amplitudne distribucije (-log p).
Standardni X-mixer (stabilna dijabatska inicijalizacija iz |+⟩^⊗nq).
Egzaktan Statevector (bez uzorkovanja, bez klasičnog optimizera).
Deterministička grid-optimizacija (nq, p, γ_scale, β_scale).

Prednosti:
Čisto kvantno: nema gradient descent-a, softmax-a, hibrida.
Iterativno „fine-tuning“ = povećavanje p direktno pojačava koncentraciju
stanja na low-cost (visoko-verovatnim) bazama.
Drugačija familija od Q8 (QAE) i Q9 (Transfer) — alternacija H_P/H_M.

Nedostaci:
Linear-ramp parametri su heuristički — nije garantovano optimalno za svako p.
Za p = 1 je QAOA često slabo; ovde se grid bira p ≤ 3 radi brzine simulacije.
Cost je izveden iz amplitude-encoded freq-a (kvantizovano u 2^nq bin-ova), ne
direktno iz 39-dimenzionog freq_vector-a → mod-39 readout i dalje meša.
"""

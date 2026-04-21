#!/usr/bin/env python3
"""
Q18 LoRA — tehnika: Low-Rank Adaptation kao lokalizovan PQC adapter
na podskupu od r qubit-a (čisto kvantno, bez klasičnog treninga i bez hibrida).

Koncept (Low-Rank Adaptation, Hu et al. 2021, kvantna forma):
  - Pretrained deo: |ψ_base⟩ = StatePreparation(amp_CSV) na svih nq qubit-a,
    gde je amp_CSV = amplitude-encoding freq_vector-a CELOG CSV-a.
  - Adapter („low-rank update“): PQC koji deluje SAMO na prvih r qubit-a
    (ostatak nq - r qubit-a = identitet). r << nq ≡ niski „rank“ adaptera.
  - Adapter parametri θ_{l,k} su DETERMINISTIČKI izvedeni iz preference
    dela CSV-a (poslednjih K redova — feedback signal, analogno Q17):
        θ_{l,k} = π · N_MAX · f_pref_norm[(k + l·r) mod N_MAX]
  - Adapter struktura po sloju l (l = 0..L_a - 1) nad prvih r qubit-a:
        Ry(θ_{l,k}) za k = 0..r-1,  zatim ring-CNOT unutar r-subsistema.

Kolo (nq qubit-a):
  1) StatePreparation(|ψ_base⟩) na svih nq qubit-a.
  2) L_a slojeva adaptera na prvih r qubit-a (ostali netaknuti).
Egzaktan Statevector → |ψ|² → bias_39 → NEXT (TOP-7).

Razlika od Q9 (Transfer) i Q16 (QAOA):
  Q9 prenosi parametre θ* u istu (punu) strukturu target PQC-a.
  Q16 je globalna QAOA alternacija nad svim qubit-ima.
  Q18 je PROSTORNO LOKALIZOVAN update — delovanje samo na r-dimenzionom
  pod-subsistemu (pravi low-rank u smislu aktivnog subspace-a).

Sve deterministički: seed=39; amp_base i θ adaptera iz CELOG CSV-a (baseline + preference).
Deterministička grid-optimizacija (nq, r, K, L_a) po cos(bias_39, freq_csv).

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
from qiskit.circuit.library import StatePreparation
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

GRID_NQ = (5, 6)
GRID_R = (2, 3)
GRID_K = (200, 500, 1000)
GRID_LA = (1, 2)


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
# Adapter parametri iz preference (tail K redova CSV-a)
# =========================
def adapter_params(H: np.ndarray, r: int, L_a: int, K: int) -> np.ndarray:
    n = int(H.shape[0])
    K_eff = int(max(1, min(K, n)))
    tail = H[n - K_eff :]
    f = freq_vector(tail)
    s = float(f.sum())
    fn = f / s if s > 0 else np.ones(N_MAX, dtype=np.float64) / N_MAX
    theta = np.zeros((L_a, r), dtype=np.float64)
    for l in range(L_a):
        for k in range(r):
            idx = (k + l * r) % N_MAX
            theta[l, k] = float(np.pi * N_MAX * fn[idx])
    return theta


# =========================
# Kolo: baseline SP + LoRA adapter na prvih r qubit-a
# =========================
def build_lora_state(H: np.ndarray, nq: int, r: int, K: int, L_a: int) -> Statevector:
    amp_base = amp_from_freq(freq_vector(H), nq)
    theta = adapter_params(H, r, L_a, K)

    qc = QuantumCircuit(nq, name="lora")
    qc.append(StatePreparation(amp_base.tolist()), range(nq))

    for l in range(L_a):
        for k in range(r):
            qc.ry(float(theta[l, k]), k)
        for k in range(r - 1):
            qc.cx(k, k + 1)
        if r > 1:
            qc.cx(r - 1, 0)

    return Statevector(qc)


def lora_state_probs(H: np.ndarray, nq: int, r: int, K: int, L_a: int) -> np.ndarray:
    sv = build_lora_state(H, nq, r, K, L_a)
    p = np.abs(sv.data) ** 2
    s = float(p.sum())
    return p / s if s > 0 else p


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
# Determ. grid-optimizacija (nq, r, K, L_a)
# =========================
def optimize_hparams(H: np.ndarray):
    f_csv = freq_vector(H)
    s = float(f_csv.sum())
    f_csv_n = f_csv / s if s > 0 else np.ones(N_MAX) / N_MAX
    best = None
    for nq in GRID_NQ:
        for r in GRID_R:
            if r >= nq:
                continue
            for K in GRID_K:
                for L_a in GRID_LA:
                    try:
                        p = lora_state_probs(H, nq, r, int(K), L_a)
                        b = bias_39(p)
                        score = cosine(b, f_csv_n)
                    except Exception:
                        continue
                    key = (score, -nq, -r, -int(K), -L_a)
                    if best is None or key > best[0]:
                        best = (
                            key,
                            dict(nq=nq, r=r, K=int(K), L_a=L_a, score=float(score)),
                        )
    return best[1] if best else None


def main() -> int:
    H = load_rows(CSV_PATH)
    if H.shape[0] < 1:
        print("premalo redova")
        return 1

    print("Q18 LoRA (PQC adapter na prvih r qubit-a): CSV:", CSV_PATH)
    print("redova:", H.shape[0], "| seed:", SEED)

    best = optimize_hparams(H)
    if best is None:
        print("grid optimizacija nije uspela")
        return 2
    print(
        "BEST hparam:",
        "nq=", best["nq"],
        "| r (rank):", best["r"],
        "| K (preference):", best["K"],
        "| L_a (adapter slojeva):", best["L_a"],
        "| cos(bias, freq_csv):", round(float(best["score"]), 6),
    )

    p = lora_state_probs(H, best["nq"], best["r"], best["K"], best["L_a"])
    pred = pick_next_combination(p)
    print("predikcija NEXT:", pred)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



"""
Q18 LoRA (PQC adapter na prvih r qubit-a): CSV: /data/loto7hh_4600_k31.csv
redova: 4600 | seed: 39
BEST hparam: nq= 5 | r (rank): 2 | K (preference): 200 | L_a (adapter slojeva): 1 | cos(bias, freq_csv): 0.893005
predikcija NEXT: (5, 7, 19, 21, 25, 27, 31)
"""



"""
Q18_LoRA_PQC.py — tehnika: Low-Rank Adaptation kao lokalizovan PQC adapter.

Pretrained (baseline): StatePreparation(|ψ_base⟩) na svih nq qubit-a,
  |ψ_base⟩ = amp iz freq_vector-a CELOG CSV-a.
Adapter (low-rank update) — aktivan samo na prvih r qubit-a (r < nq):
  L_a slojeva Ry(θ_{l,k}) + ring-CNOT unutar r-subsistema.
  θ_{l,k} = π · N_MAX · f_pref_n[(k + l·r) mod N_MAX]
    (deterministički iz poslednjih K redova CSV-a = preference / feedback).
Preostali nq - r qubit-a ostaju netaknuti (identitet) → „low rank“ u smislu
  aktivnog subsistema.

Tehnike:
StatePreparation za pretrained deo.
Prostorno-lokalizovan PQC adapter (Ry + ring-CNOT) na r-subsistemu.
Deterministički parametri iz preference dela CSV-a (feedback signal).
Egzaktan Statevector (bez uzorkovanja, bez gradient descent-a).
Deterministička grid-optimizacija (nq, r, K, L_a).

Prednosti:
Kvantni analog LoRA-e: samo r-dimenzioni aktivni subsistem = ograničen „rank“
modifikacije; ostatak pretrained unitary-ja ostaje netaknut.
Čisto kvantno: nema klasičnog treninga, optimizera, softmax-a ni hibrida.
Jeftino: nq qubit-a bez dodatnih aux-a; adapter depth L_a ≤ 2.

Nedostaci:
„Rank“ je izjednačen sa brojem adapter-qubit-a — u klasičnoj LoRA-i je rank broj
dimenzija ΔW-a; ovo je kvantna analogija, ne striktni ekvivalent.
Preference signal je tail poslednjih K redova CSV-a (recentnost), ne „human“ feedback.
mod-39 readout meša stanja (dim 2^nq ≠ 39).
"""

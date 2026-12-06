from dataclasses import dataclass
from pathlib import Path
import math

import numpy as np
import pandas as pd

from scipy.optimize import brentq
from scipy.special import lambertw


# BITS_PER_FEATURE_VECTOR = 128 # Was
BITS_PER_FEATURE_VECTOR = 16
# MIN_BITS = 4 # Was
MIN_BITS = 1
MAX_BITS = 16


@dataclass
class Channel:
    bandwidth_hz: np.ndarray
    gamma: np.ndarray
    total_time_s: float
    total_energy_j: float

def load_gain_table(path: Path):
    """Uses empirical integer DG, not the interpolated DG, for final P1 comparisons."""
    df = pd.read_csv(path)
    required = {"client_id", "bits", "gain"}
    if not required.issubset(df.columns):
        raise ValueError(f"DG CSV must contain columns {sorted(required)}")
    if df.duplicated(["client_id", "bits"]).any():
        raise ValueError("Duplicate client_id/bits rows in DG CSV")
    clients = sorted(int(x) for x in df.client_id.unique())
    if clients != list(range(len(clients))):
        raise ValueError("Client IDs must be contiguous, starting at zero")
    bit_grid = np.arange(MIN_BITS, MAX_BITS + 1)
    gains = np.stack([
        df.loc[df.client_id == k].set_index("bits").reindex(bit_grid)["gain"].to_numpy(dtype=float)
        for k in clients
    ])
    if not np.isfinite(gains).all():
        raise ValueError(f"DG table missing bits {MIN_BITS}..{MAX_BITS} for one or more clients")
    return gains


def bits_at(gains, b):
    b = np.asarray(b, dtype=int)
    return float(np.sum(gains[np.arange(len(b)), b - MIN_BITS]))

def _q_inverse(x):
    """Invert q(z)=1+(z-1)exp(z) for z>0; q is increasing."""
    x = np.asarray(x, dtype=float)
    z = np.empty_like(x)
    small = x < 1e-7
    # q(z) ~ z^2/2 for z close to zero; avoids branch-point cancellation.
    z[small] = np.sqrt(2 * x[small])
    if np.any(~small):
        arg = (x[~small] - 1) / math.e
        z[~small] = 1 + np.real(lambertw(arg, k=0))
    return np.maximum(z, 1e-14)


def min_energy_time_allocation(b, ch: Channel):
    """P4: globally solve convex minimum-energy time allocation for fixed b.

    Uses scalar dual bisection rather than running a generic optimizer for
    each candidate. All users transmit positive bits, so optimal time uses
    the full shared time budget under this ideal Shannon model.

    Normalized energy e=E/Ebudget and time tau=T/Tmax:
      e_k(tau)=tau/a_k * exp(c_k/tau)-tau/a_k
      a_k=gamma_k*Ebudget/Tmax, c_k=128*b_k*ln(2)/(B_k*Tmax).
    KKT of P4 gives lambda=a_k^-1 [1+(z-1)exp(z)], z=c_k/tau_k.
    """
    b = np.asarray(b, dtype=float)
    if np.any(b < MIN_BITS) or np.any(b > MAX_BITS):
        raise ValueError(f"Bitwidth outside {MIN_BITS}..{MAX_BITS}")
    a = ch.gamma * ch.total_energy_j / ch.total_time_s
    c = BITS_PER_FEATURE_VECTOR * b * math.log(2) / (ch.bandwidth_hz * ch.total_time_s)
    if np.any(a <= 0) or np.any(c <= 0):
        raise ValueError("Invalid channel parameters or bitwidth")

    def tau_given_dual(lam):
        return c / _q_inverse(lam * a)

    low, high = 1e-22, 1.0
    # At low lambda, sum(tau) should be greater than 1.
    while float(np.sum(tau_given_dual(low))) < 1:
        low /= 100
        if low < 1e-290:
            raise ArithmeticError("Could not bracket P4 dual variable (low)")
    while float(np.sum(tau_given_dual(high))) > 1:
        high *= 10
        if high > 1e290:
            raise ArithmeticError("Could not bracket P4 dual variable (high)")

    lam = brentq(lambda u: float(np.sum(tau_given_dual(math.exp(u))) - 1),
                 math.log(low), math.log(high), xtol=1e-12)
    tau = tau_given_dual(math.exp(lam))
    tau = tau / np.sum(tau)  # clean up minor floating point root residual
    z = c / tau
    if np.max(z) > 700:
        return float("inf"), tau * ch.total_time_s, np.full_like(tau, np.inf)
    energy_normalized = tau * np.expm1(z) / a
    energies = energy_normalized * ch.total_energy_j
    return float(np.sum(energies)), tau * ch.total_time_s, energies

def assert_solution_valid(sol, ch):
    """Numerically verify P1 feasibility and physical payload capacity."""
    b = np.asarray(sol["bits"], dtype=int)
    E = np.asarray(sol["energies"], dtype=float)
    T = np.asarray(sol["times"], dtype=float)
    if (np.any((b < MIN_BITS) | (b > MAX_BITS)) or np.any(E <= 0)
            or np.any(T <= 0) or np.any(~np.isfinite(E))
            or np.any(~np.isfinite(T))):
        raise AssertionError("Nonpositive or nonfinite resource allocation")
    capacity = T * ch.bandwidth_hz * np.log2(1 + ch.gamma * E / T)
    violations = np.maximum(BITS_PER_FEATURE_VECTOR * b - capacity, 0)
    if (float(sum(E)) > ch.total_energy_j * (1 + 2e-6)
            or float(sum(T)) > ch.total_time_s * (1 + 2e-6)
            or float(np.max(violations)) > 5e-3):
        raise AssertionError("Resource allocation violates P1 constraints")
    return {"max_payload_violation_bits": float(np.max(violations)),
            "energy_utilization": float(sum(E) / ch.total_energy_j),
            "time_utilization": float(sum(T) / ch.total_time_s)}

def append_solution_rows(all_rows, scheme, sol, gains, ch, snr, offsets, budget_ref):
    for k, b in enumerate(sol["bits"]):
        E = float(sol["energies"][k]); T = float(sol["times"][k]); P = E / T
        all_rows.append({
            "scheme": scheme, "reference_snr_db": float(snr),
            "client_id": int(k), "offset_db": float(offsets[k]),
            "client_reference_snr_db": float(snr + offsets[k]),
            "reference_power_w": float(budget_ref), "gamma_per_w": float(ch.gamma[k]),
            "bits": int(b), "payload_bits": int(BITS_PER_FEATURE_VECTOR * b),
            "power_w": P, "energy_j": E, "time_s": T,
            "capacity_bits": float(T * ch.bandwidth_hz[k] * np.log2(1 + ch.gamma[k] * P)),
            "actual_snr_db": float(10 * np.log10(ch.gamma[k] * P)),
            "dg": float(gains[k, int(b) - MIN_BITS]),
            "system_sum_dg": float(sol["dg"]),
            "system_avg_dg": float(sol["dg"] / len(gains)),
            "energy_budget_j": float(ch.total_energy_j),
            "time_budget_s": float(ch.total_time_s),
        })
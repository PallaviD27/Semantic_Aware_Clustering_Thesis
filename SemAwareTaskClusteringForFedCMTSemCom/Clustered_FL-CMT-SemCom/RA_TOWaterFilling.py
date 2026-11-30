"""P1 integer recovery guided by P4; NOT exhaustive enumeration.

Start from floor(beta), which is feasible when beta comes from a
feasible continuous solution.

Search for feasible DG-improving moves using:
1. Single-client increases of up to local_jumps bits.
2. Asymmetric exchanges: increase one client's bits by up to
   local_jumps while decreasing another client's bits.

Accept the feasible candidate with the largest DG improvement.
Repeat until no improving move exists.

This is a local-search heuristic, not a global optimization method.
"""


from __future__ import annotations

import math
import csv

import numpy as np

from scipy.interpolate import PchipInterpolator

from RA_Common import (
    BITS_PER_FEATURE_VECTOR,
    MIN_BITS,
    MAX_BITS,
    Channel,
    bits_at,
    min_energy_time_allocation,
)

def make_interpolators(gains):
    """P2: differentiable DG representation matching all integer table entries."""
    grid = np.arange(MIN_BITS, MAX_BITS + 1, dtype=float)
    interpolants = [PchipInterpolator(grid, row) for row in gains]
    curvature = []
    for pchip in interpolants:
        # PCHIP is C1, with piecewise-linear second derivative. A bound on
        # |G''| is found at each interval's two one-sided endpoints.
        sample = []
        for b in range(MIN_BITS, MAX_BITS):
            sample.extend([b + 1e-8, b + 1 - 1e-8])
        L = float(np.max(np.abs(pchip.derivative(2)(sample))))
        curvature.append(max(1.05 * L, 1e-8))
    return interpolants, np.asarray(curvature)


def solve_sca(gains, ch: Channel, seed_bits, max_iterations=100,
              tolerance=1e-6, solver_name="CLARABEL"):
    """P2/P3: solve continuous relaxation by successive convex minorization.

    NO BITWIDTH GRID SEARCH HERE. This is the proposed algorithm's core.
    Each P3 is a convex program; KKT of P3 yields the implicit DG-aware
    water-filling relationship discussed in the mathematical derivation.
    """
    try:
        import cvxpy as cp
    except ImportError as ex:
        raise RuntimeError("Install CVXPY for SCA: pip install cvxpy clarabel") from ex

    n = gains.shape[0]
    interp, L = make_interpolators(gains)
    b0 = np.asarray(seed_bits, dtype=int)
    e0, t0, energies0 = min_energy_time_allocation(b0, ch)
    if e0 > ch.total_energy_j * (1 + 1e-7):
        raise ValueError(f"Initial bits {b0.tolist()} are infeasible")

    beta0 = b0.astype(float)
    energy_norm0 = energies0 / ch.total_energy_j
    time_norm0 = t0 / ch.total_time_s
    a = ch.gamma * ch.total_energy_j / ch.total_time_s
    capacity_factor = ch.total_time_s * ch.bandwidth_hz / math.log(2)
    history = []

    for iteration in range(max_iterations):
        # P3(n): concave quadratic LOWER approximation of P2 objective.
        beta = cp.Variable(n)
        e = cp.Variable(n, nonneg=True)      # E_k / E_budget
        tau = cp.Variable(n, nonneg=True)    # T_k / T_max
        d = np.array([float(p.derivative()(beta0[k])) for k, p in enumerate(interp)])
        obj = cp.sum(cp.multiply(d, beta - beta0)
                     - 0.5 * cp.multiply(L, cp.square(beta - beta0)))

        # Perspective log: -rel_entr(tau, tau+a*e)/ln(2)
        # This is concave in (e,tau) and CVXPY recognizes the DCP form.
        cap = cp.multiply(capacity_factor,
                          -cp.rel_entr(tau, tau + cp.multiply(a, e)))
        constraints = [
            beta >= MIN_BITS, beta <= MAX_BITS,
            cp.sum(e) <= 1,
            cp.sum(tau) <= 1,
            BITS_PER_FEATURE_VECTOR * beta <= cap,
        ]
        problem = cp.Problem(cp.Maximize(obj), constraints)
        try:
            problem.solve(solver=solver_name, warm_start=True,
                          verbose=False)
        except cp.error.SolverError as ex:
            raise RuntimeError(f"P3 solver failed: {ex}") from ex
        if problem.status not in ("optimal", "optimal_inaccurate"):
            raise RuntimeError(f"P3 did not solve: {problem.status}")
        beta_next = np.asarray(beta.value, dtype=float)
        e_next = np.asarray(e.value, dtype=float)
        tau_next = np.asarray(tau.value, dtype=float)
        if not np.isfinite(beta_next).all():
            raise RuntimeError("P3 returned nonfinite bitwidths")
            # Numerical check of P3's constraints using original physical capacity.
        tau_safe = np.maximum(tau_next, 1e-14)
        capacity = ch.total_time_s * ch.bandwidth_hz * tau_safe * np.log2(
            1 + a * np.maximum(e_next, 0) / tau_safe)
        violation = max(
            float(np.max(BITS_PER_FEATURE_VECTOR * beta_next - capacity)),
            float(np.sum(e_next) - 1), float(np.sum(tau_next) - 1),
            float(np.max(MIN_BITS - beta_next)),
            float(np.max(beta_next - MAX_BITS)), 0.0)
        if violation > 2e-3:  # capacity tolerance is in transmitted bits
            raise RuntimeError(f"P3 feasibility error: {violation:.3g}")
        objective_actual = sum(float(interp[k](beta_next[k])) for k in range(n))
        history.append({"iteration": iteration + 1,
                        "dg_interpolated": objective_actual,
                        "max_bit_change": float(np.max(np.abs(beta_next - beta0))),
                        "beta": beta_next.tolist()})
        if len(history) > 1 and objective_actual < history[-2]["dg_interpolated"] - 1e-4:
            raise RuntimeError("SCA decreased objective; check solver precision")
        change = float(np.max(np.abs(beta_next - beta0)))
        beta0, energy_norm0, time_norm0 = beta_next, e_next, tau_next
        if change < tolerance:
            break
    return beta0, energy_norm0 * ch.total_energy_j, time_norm0 * ch.total_time_s, history

def integer_recovery(beta, gains, ch: Channel, local_jumps=2):
    """P1 integer recovery guided by P4; NOT exhaustive enumeration.

    Start with floor(beta), guaranteed feasible if beta came from a feasible
    P2 solution. Then accept the best feasible positive-DG local move among
    one-client +1..+local_jumps, and optionally exchange moves (+j,-j).
    This is a LOCAL search (heuristic), not global grid search.
    """
    b = np.clip(np.floor(beta + 1e-9), MIN_BITS, MAX_BITS).astype(int)
    memo = {}

    def p4(x):
        key = tuple(int(v) for v in x)
        if key not in memo:
            memo[key] = min_energy_time_allocation(x, ch)
        return memo[key]

    initial_energy, _, _ = p4(b)
    if initial_energy > ch.total_energy_j * (1 + 1e-6):
        raise RuntimeError("Rounded allocation is not feasible: check SCA numerical tolerance")

    trajectory = []
    while True:
        base_dg = bits_at(gains, b)
        # base_energy = p4(b)[0]
        candidates = set()
        n = len(b)
        for k in range(n):
            for step in range(1, local_jumps + 1):

                # Single-client bit increase
                if b[k] + step <= MAX_BITS:
                    v = b.copy()
                    v[k] += step
                    candidates.add(tuple(v))

                # Asymmetric bit exchange
                for j in range(n):
                    if j == k or b[k] + step > MAX_BITS:
                        continue

                    for remove in range(1, b[j] - MIN_BITS + 1):
                        v = b.copy()
                        v[k] += step
                        v[j] -= remove
                        candidates.add(tuple(v))
        best = None
        best_score = -float("inf")
        for cand in sorted(candidates):
            cand = np.asarray(cand, dtype=int)
            delta = bits_at(gains, cand) - base_dg
            if delta <= 1e-9:
                continue
            energy, _, _ = p4(cand)
            if energy > ch.total_energy_j * (1 + 1e-8):
                continue
            # extra_energy = max(energy - base_energy, 0)
            # Primary goal: higher DG. Efficiency breaks near-equal ties. NOT TRUE
            score = delta
            if score > best_score:
                best_score = score
                best = cand
        if best is None:
            break
        b = best
        trajectory.append({"bits": b.tolist(), "dg": bits_at(gains, b),
                           "energy_j": p4(b)[0]})
    energy, times, energies = p4(b)
    return b, energies, times, trajectory

def select_feasible_seeds(ch, n, first):
    """Deterministic multi-start choices, not an integer grid search."""
    candidates = [first, MIN_BITS, 5, 8, 11, 14]
    result = []
    for v in dict.fromkeys(candidates):
        b = np.full(n, v, dtype=int)
        try:
            if min_energy_time_allocation(b, ch)[0] <= ch.total_energy_j * (1 + 1e-9):
                result.append(b)
        except (ArithmeticError, ValueError):
            continue
    return result

def propose_allocation(gains, ch, initial_bits, local_jumps, iterations, solver):
    """P2/P3 SCA and P4 local integer recovery. NEVER calls P1 enumeration."""
    best = None
    records = []
    for seed in select_feasible_seeds(ch, len(gains), initial_bits):
        try:
            beta, continuous_E, continuous_T, history = solve_sca(
                gains, ch, seed, max_iterations=iterations, solver_name=solver)
            final_bit_change = history[-1]["max_bit_change"]

            converged = final_bit_change < 1e-6
            b, energies, times, recovery = integer_recovery(
                beta, gains, ch, local_jumps=local_jumps)
            val = bits_at(gains, b)
            records.append({
                "seed": seed.tolist(),
                "beta": beta.tolist(),
                "integer_bits": b.tolist(),
                "sum_dg": val,
                "sca_iterations": len(history),
                "final_bit_change": final_bit_change,
                "converged": converged,
                "recovery_steps": len(recovery),
                "status": "ok" if converged else "max_iterations_reached",
            })
            if best is None or val > best["dg"]:
                best = {"bits": b, "energies": energies, "times": times,
                        "dg": val, "beta": beta, "continuous_E": continuous_E,
                        "continuous_T": continuous_T, "history": history,
                        "recovery": recovery, "seed": seed.tolist(),
                        "converged": converged,}
        except (RuntimeError, ValueError, ArithmeticError, OverflowError) as exc:
            records.append({"seed": seed.tolist(), "status": "failed", "error": str(exc)})
    return best, records


def continuous_kkt_diagnostic(sol, gains, ch):
    """Stationarity diagnostic for converged P2, NEVER for integer bitwidths.

    Equation from Step 5 (for clients with STRICT interior beta, positive E/T,
    and binding capacity): M_E ~ lambda, M_T ~ nu. A small residual alone
    doesn't prove optimality; check convergence, complementarity, and bounds.
    """
    beta = np.asarray(sol["beta"])
    E = np.asarray(sol["continuous_E"])
    T = np.asarray(sol["continuous_T"])
    interp, _ = make_interpolators(gains)
    deriv = np.array([float(p.derivative()(beta[k])) for k, p in enumerate(interp)])
    snr = ch.gamma * E / np.maximum(T, 1e-30)
    ME = deriv * ch.bandwidth_hz * ch.gamma / (BITS_PER_FEATURE_VECTOR * math.log(2) * (1 + snr))
    MT = deriv * ch.bandwidth_hz / (BITS_PER_FEATURE_VECTOR * math.log(2)) * (np.log1p(snr) - snr / (1 + snr))
    capacity = T * ch.bandwidth_hz * np.log2(1 + snr)
    interior = (beta > MIN_BITS + 1e-3) & (beta < MAX_BITS - 1e-3) & (np.abs(capacity - BITS_PER_FEATURE_VECTOR * beta) < 0.5)
    indices = np.flatnonzero(interior)
    def spread(arr):
        if len(indices) < 2:
            return None
        values = arr[indices]
        return float((values.max() - values.min()) / max(np.mean(np.abs(values)), 1e-14))
    return {"interior_clients": indices.tolist(),
            "marginal_energy": ME.tolist(), "marginal_time": MT.tolist(),
            "relative_energy_spread": spread(ME),
            "relative_time_spread": spread(MT),
            "converged_bit_change": sol["history"][-1]["max_bit_change"] if sol["history"] else None,
            "note": "Equalization expected only for converged, interior, active-capacity clients. Not applicable to rounded bits."}

def write_solution(out_dir, name, bits, energies, times, ch, gains):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in range(len(bits)):
        power = energies[k] / times[k]
        capacity = times[k] * ch.bandwidth_hz[k] * np.log2(1 + ch.gamma[k] * power)
        rows.append({"client_id": k, "bits": int(bits[k]), "dg": float(gains[k, bits[k] - MIN_BITS]),
                     "energy_j": float(energies[k]), "time_s": float(times[k]),
                     "power_w": float(power), "gamma_per_w": float(ch.gamma[k]),
                     "capacity_bits": float(capacity), "payload_bits": int(BITS_PER_FEATURE_VECTOR * bits[k]),
                     "actual_snr_db": float(10 * np.log10(ch.gamma[k] * power))})
    with (out_dir / f"{name}.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    return rows
import numpy as np
from itertools import product
from RA_Common import (MAX_BITS,
                       MIN_BITS,
                       min_energy_time_allocation,
                       Channel,
                       bits_at)

def exact_benchmark(gains, ch: Channel):
    """P1 global discrete benchmark ONLY; never called from solve_sca/recovery."""
    best = None
    feasible = 0
    for combo in product(range(MIN_BITS, MAX_BITS + 1), repeat=gains.shape[0]):
        b = np.asarray(combo, dtype=int)
        total_e, times, energies = min_energy_time_allocation(b, ch)
        if total_e <= ch.total_energy_j * (1 + 1e-9):
            feasible += 1
            val = bits_at(gains, b)
            if best is None or val > best["dg"]:
                best = {"bits": b.tolist(), "dg": val, "energies_j": energies.tolist(),
                        "times_s": times.tolist(), "total_energy_j": total_e}
    return best, feasible
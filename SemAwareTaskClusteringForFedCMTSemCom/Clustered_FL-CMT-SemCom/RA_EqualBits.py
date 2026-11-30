import numpy as np
from RA_Common import (MIN_BITS,
                       MAX_BITS,
                       bits_at,
                       min_energy_time_allocation)


def equal_bits_baseline(gains, ch):
    """OPTIONAL CONTROL: equal integer bitwidths, P4-optimal times/energies.

    Chooses highest feasible common bitwidth (rather than maximizing DG).
    """
    for val in range(MAX_BITS, MIN_BITS - 1, -1):
        b = np.full(len(gains), val)
        total, t, e = min_energy_time_allocation(b, ch)
        if total <= ch.total_energy_j * (1 + 1e-9):
            return {"bits": b, "energies": e, "times": t,
                    "dg": bits_at(gains, b)}
    return None
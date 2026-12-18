"""X14 re-publication beyond the largest provisioned sketch: one sketch of 2^a*m cells against 2^a sketches of m cells
over a partition of the keys by a fresh hash, with random keys, 200 trials per point.

    python -m omission.x14_partition          # -> results/paper2/x14_partition.csv
"""
import hashlib

import numpy as np
import pandas as pd

from finverity.config import RESULTS
from omission.iblt import Sketch
from omission.protocol import epoch_seed

M, T = 192, 200


def main() -> None:
    rng = np.random.default_rng(5)
    rows = []
    for d in (150, 300, 600, 1200, 2400):
        for a in (1, 2, 3, 4):
            if M * 2**a < d:          # below the peeling threshold either way
                continue
            whole = part = 0
            for t in range(T):
                keys = rng.integers(0, 2**63, (d, 4), dtype=np.uint64)
                signs = rng.choice([-1, 1], d).astype(np.int64)
                ok, _, _ = Sketch.empty(M * 2**a, epoch_seed(t, a)).insert(keys, signs).decode()
                whole += ok
                seed = epoch_seed(t, 100 + a)
                h = np.array([int.from_bytes(hashlib.blake2b(k.tobytes(), key=seed, digest_size=8).digest(), "little")
                              % 2**a for k in keys])
                allok = True
                for j in range(2**a):
                    s = h == j
                    ok, _, _ = Sketch.empty(M, epoch_seed(t * 1000 + j, a)).insert(keys[s], signs[s]).decode()
                    allok &= ok
                part += allok
            rows.append(dict(d=d, a=a, cells=M * 2**a, ratio=M * 2**a / d, whole=whole / T, partition=part / T))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "paper2" / "x14_partition.csv", index=False)


if __name__ == "__main__":
    main()

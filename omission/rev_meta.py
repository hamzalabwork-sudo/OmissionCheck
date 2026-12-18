"""Size of the dataset selected by OMISSION_DATASET, for the cross-dataset table (results/.../meta.json).

    OMISSION_DATASET=LI-Small python -m omission.rev_meta
"""
import json

from . import data
from .run import OUT


def main() -> None:
    t = data.transfers()
    OUT.mkdir(parents=True, exist_ok=True)
    meta = dict(dataset=data.DATASET, transfers=len(t), banks=len(data.ranking()),
                laundering_share=float(t["laundering"].mean()), intra_bank=float((t.payer == t.payee).mean()))
    (OUT / "meta.json").write_text(json.dumps(meta))
    print(meta)


if __name__ == "__main__":
    main()

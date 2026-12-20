"""LaTeX rows of the tables added in the revision (Dec 2026), generated from the result files so that no number is
retyped: the heavy-tailed lag sensitivity (x5b), the cross-dataset check (x1, x2, x4exact, x5 per dataset), the feed
check (x13) and the partitioned re-publication (x14).

    python -m omission.rev_tables
"""
from __future__ import annotations

import json

import pandas as pd

from finverity.config import RESULTS

RES = RESULTS / "paper2"
DATASETS = [("HI-Small", RES), ("LI-Small", RES / "datasets" / "LI-Small"), ("HI-Medium", RES / "datasets" / "HI-Medium")]
MODEL_LABEL = {"exponential": "Exponential", "lognormal": r"Lognormal, $\sigma=1.5$", "lomax": r"Lomax, shape 1.5",
               "operations": "Operational"}


def n(x, d=0) -> str:
    return f"{x:,.{d}f}".replace(",", "{,}")


def p(x, d=1) -> str:
    return "--" if pd.isna(x) else f"{100 * x:.{d}f}\\%"


def lagtail() -> str:
    d = pd.concat([pd.read_csv(f) for f in sorted(RES.glob("x5b_lagtail_*.csv"))])
    d["false_day"] = (d.decoded - d.malicious_decoded) / (d.epochs / 24)
    rows = []
    for model in MODEL_LABEL:
        g = d[d.model == model].sort_values("close_min")
        if g.empty:
            continue
        r0 = g.iloc[0]
        head = (rf"\multirow{{{len(g)}}}{{*}}{{\shortstack[l]{{{MODEL_LABEL[model]}\\ median {r0.lag_median:.1f}, p99 "
                rf"{n(r0.lag_p99)}\\ $>$1\,h {p(r0.lag_over_60, 2)}, $>$1\,d {p(r0.lag_over_1440, 2)}}}}}")
        for i, r in enumerate(g.itertuples()):
            rows.append(f"{head if i == 0 else ''} & {n(r.close_min)} & {p(r.false_rate, 3)} & {p(r.complete_first, 0)} & "
                        f"{n(r.m_max)} & {p(r.alert_precision)} & {p(r.malicious_recall)} & {n(r.false_day, 1)} \\\\")
        rows.append(r"\midrule")
    return "\n".join(rows[:-1])


def datasets() -> str:
    cols = {}
    for name, path in DATASETS:
        if not (path / "x2_scenarios.csv").exists():
            continue
        meta = json.loads((path / "meta.json").read_text()) if (path / "meta.json").exists() else {}
        x1 = pd.read_csv(path / "x1_coverage.csv").set_index("members")
        x2 = pd.read_csv(path / "x2_scenarios.csv").set_index("scenario")
        x4 = pd.read_csv(path / "x4_exact.csv").set_index("c")
        x5 = pd.read_csv(path / "x5_benign.csv")
        x5 = x5[(x5.canon == "canonical") & (x5.lag_min == 5.0) & x5.attack].set_index("close_min")
        ins = x2[x2.index.str.startswith("insider")]
        col = {
            "Transfers (millions)": n(meta.get("transfers", float("nan")) / 1e6, 2),
            "Banks": n(meta.get("banks", float("nan"))),
            "Laundering share of transfers": p(meta.get("laundering_share", float("nan")), 3),
            "Hourly epochs": n(x2.loc["honest", "epochs"]),
            "Covered transfers, $N=1{,}000$": n(json.loads((path / "x2_config.json").read_text())["covered_transfers"]),
            r"Laundering legs covered, $N=10$ / $1{,}000$": f"{p(x1.loc[10, 'laundering'])} / {p(x1.loc[1000, 'laundering'])}",
            "Untampered epochs flagged": n(x2.loc["honest", "ours_false_epochs"]),
            r"Insider deletions (5 banks): legs; flagged; localised": (
                f"{n(ins.attacked_transfers.sum())}; {p(ins.ours_epoch_detection.min())}; "
                f"{p((ins.ours_item_recall * ins.attacked_transfers).sum() / ins.attacked_transfers.sum())}"),
            "Substitution: per-pair totals / protocol": (
                f"{p(x2.filter(like='substitution', axis=0).totals_tx_detection.iloc[0])} / "
                f"{p(x2.filter(like='substitution', axis=0).ours_epoch_detection.iloc[0])}"),
            r"Random omission $p=10^{-3}$: epochs decoded": p(x2.loc["random p=0.001", "ours_complete_share"]),
            r"Precision, $\mu=5$, $\delta=15$ / $60$ min": f"{p(x5.loc[15, 'alert_precision'])} / {p(x5.loc[60, 'alert_precision'])}",
            "Optimal ten-bank coalition hides": p(x4.loc[10, "share_covered"]),
        }
        cols[name] = col
    names = list(cols)
    keys = list(next(iter(cols.values())))
    head = " & ".join(["Measure"] + names) + r" \\\midrule"
    body = [" & ".join([k] + [cols[c][k] for c in names]) + r" \\" for k in keys]
    return "\n".join([head] + body)


def partition() -> str:
    d = pd.read_csv(RES / "x14_partition.csv")
    return "\n".join(f"{r.d} & {r.a} & {n(r.cells)} & {r.ratio:.2f} & {p(r.whole)} & {p(r.partition)} \\\\"
                     for r in d.itertuples())


FEED_LABEL = {"exclude_format": "One payment type excluded at one bank (cheques)",
              "exclude_onus": "On-us transfers excluded at one bank",
              "etl_loss_0.0001": r"Random loss in loading, $p=10^{-4}$",
              "etl_loss_0.001": r"Random loss in loading, $p=10^{-3}$",
              "missed_batch": "One 6-hour load missed at 10 banks",
              "mapping_error": r"Counterparty account mis-mapped, 1\% of one bank"}


def feed() -> str:
    """Rows of the monitoring-feed table (Experiment VIII) from x13_feed.csv. Flagged, localised and totals are whole
    shares (no decimal); the share decoded at the first size keeps one decimal below 100%."""
    d = pd.read_csv(RES / "x13_feed.csv")
    w = lambda x: f"{100 * x:.0f}\\%"
    q = lambda x: w(x) if x == 1 else p(x)
    return "\n".join(
        f"{FEED_LABEL.get(r.scenario, r.description)} & {n(r.records)} ({r.laundering_records}) & {p(r.onus_share)} & "
        f"{n(r.bank_epochs)} & {w(r.sketch_flagged)} & {q(r.decoded_at_m)} / {w(r.decoded_final)} ({n(r.m_max)}) & "
        f"{w(r.items_localised)} & {w(r.totals_flagged)} \\\\" for r in d.itertuples())


def chain_b100() -> str:
    """Summary of the Besu runs with the 100 busiest banks (results/paper2/chain_B100), next to the 16-bank runs."""
    import glob
    out = []
    for banks, d in ((16, RES / "chain"), (100, RES / "chain_B100")):
        for mode in ("commit", "publish", "accumulate"):
            f = sorted(glob.glob(str(d / f"besu_{mode}_m192_B{banks}_tx.csv")))
            if not f:
                continue
            t = pd.read_csv(f[0])
            e = pd.read_csv(f[0].replace("_tx", "_epochs"))
            rv = t[t.phase == "reveal"]
            g = t.groupby("phase").gas.median()
            first = rv.groupby("contract_epoch").gas.max().median() if mode == "accumulate" else None
            later = rv[rv.gas < rv.groupby("contract_epoch").gas.transform("max")].gas.median() if mode == "accumulate" else None
            out.append(dict(banks=banks, mode=mode, epochs=len(e),
                            exact=int(((e.found == e.residual) & (e.spurious == 0)).sum()),
                            dropout_exact=int((e.dropout & (e.found == e.residual) & (e.spurious == 0)).sum()),
                            books=g.get("books"), sketch=g.get("sketch"), sum=g.get("aggregate"),
                            reveal=rv.gas.median() if mode == "publish" else None, acc_first=first, acc_later=later,
                            txs=len(t), latency=round(t.latency_s.median(), 2),
                            tx_per_block=t.groupby("block").size().median(), max_block_gas=t.groupby("block").gas.sum().max()))
    return pd.DataFrame(out).to_string()


if __name__ == "__main__":
    for f in (lagtail, datasets, feed, partition, chain_b100):
        try:
            print(f"% ---- {f.__name__}\n{f()}\n")
        except FileNotFoundError as e:
            print(f"% ---- {f.__name__}: missing {e.filename}\n")

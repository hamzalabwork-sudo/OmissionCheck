"""Paper 2 experiments on IBM AML (no blockchain needed; chain costs are in chain.py).

X1 coverage    two-witness coverage of transfers, value and laundering legs vs consortium size
X2 detection   attacks vs the protocol and the baselines over every hourly epoch
X3 sizing      decoding success vs sketch size / residual size
X4 collusion   laundering value a coalition of c member banks can hide (greedy; x4exact: the MILP optimum)
X5 benign      false discrepancies from fees, FX, booking lag and returns; closing delay; alert precision
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time

import numpy as np
import pandas as pd

from finverity.config import RESULTS

from . import data, protocol as P
from .iblt import Sketch, threshold

OUT = RESULTS / "paper2" if data.DATASET == "HI-Small" else RESULTS / "paper2" / "datasets" / data.DATASET
N_DEFAULT = 1000
M_DEFAULT = 192
KAPPA = 16


def _low_priority():
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def x1_coverage():
    t = data.transfers()
    inter = (t["payer"] != t["payee"]).to_numpy()
    L = t["laundering"].to_numpy()
    amt = t["usd"].to_numpy()
    rows = []
    for n in [10, 20, 30, 40, 50, 100, 250, 500, 1000, 2000, 5000, None]:
        mem = data.members(n)
        cov = data.covered(t, mem)
        a = t["payer"].isin(mem).to_numpy()
        b = t["payee"].isin(mem).to_numpy()
        member_any = a | b
        rows.append(dict(members=n or len(data.ranking()), transfers=cov.mean(), laundering=cov[L].mean(),
                         laundering_value=amt[cov & L].sum() / amt[L].sum(),
                         member_transfers=member_any.mean(),
                         covered_of_member=cov.sum() / member_any.sum(),
                         laundering_covered_of_member=(cov & L).sum() / (member_any & L).sum(),
                         intra_bank=(~inter).mean(), laundering_intra=(~inter)[L].mean()))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "x1_coverage.csv", index=False)
    print(df.round(4).to_string())


def _epochs(books: P.Books):
    order = np.argsort(books.epoch, kind="stable")
    ep = books.epoch[order]
    cuts = np.flatnonzero(np.diff(ep)) + 1
    for part in np.split(order, cuts):
        yield int(books.epoch[part[0]]), books.take(part)


def _scenarios(books: P.Books, sel: pd.DataFrame, rng):
    L = sel["laundering"].to_numpy()
    yield P.Attack("honest", books)
    for p in (1e-4, 1e-3, 1e-2):
        yield P.random_omission(books, p, rng)
    # the member banks with the most covered laundering legs
    lb = pd.Series(books.bank[L[books.tx]]).value_counts()
    for bank in lb.index[:5]:
        yield P.targeted_laundering(books, L, int(bank))
    busiest = int(pd.Series(books.bank).value_counts().index[0])
    yield P.substitution(books, busiest, 5, rng)
    yield P.alteration(books, busiest, 5, rng)
    # the two member banks that share the most laundering legs
    lsel = sel[sel["laundering"]]
    pair = pd.Series(list(zip(np.minimum(lsel.payer, lsel.payee), np.maximum(lsel.payer, lsel.payee)))).value_counts()
    yield P.collusion(books, L, set(int(x) for x in pair.index[0]))


def x2_detection(n_members: int = N_DEFAULT, m: int = M_DEFAULT, kappa: int = KAPPA, mask_every: int = 24):
    sel, keys = data.covered_keys(n_members)
    banks = np.array(sorted(data.members(n_members)), dtype=np.int64)
    books = P.honest_books(sel, keys)
    rng = np.random.default_rng(2026)
    ep_rows, sc_rows = [], []
    for att in _scenarios(books, sel, rng):
        t0 = time.time()
        attacked = att.attacked_tx
        bad_cells = P.baseline_totals(att.books)
        res = []
        every = 1 if att.name == "honest" else mask_every  # the honest run masks every epoch
        for e, b in _epochs(att.books):
            r, _, _ = P.run_epoch(b, banks, m, e, kappa if e % every == 0 else None)
            res.append(r)
            ep_rows.append(dict(scenario=att.name, **r.__dict__, masked=e % every == 0))
        R = pd.DataFrame([r.__dict__ for r in res])
        # attacked transfers caught by each scheme
        a_tx = np.array(sorted(attacked), dtype=np.int64)
        if len(a_tx):
            s = sel.iloc[a_tx]
            cell_hit = np.array([c in bad_cells for c in zip(s["payer"], s["payee"], s["epoch"])])
            tr_keys = {tuple(k.tolist()) for k in keys[a_tx]}
        else:
            cell_hit = np.array([], bool)
            tr_keys = set()
        att_epochs = set(sel["epoch"].to_numpy()[a_tx].tolist()) if len(a_tx) else set()
        s_a = sel.iloc[a_tx]
        att_cells = set(zip(s_a["payer"], s_a["payee"], s_a["epoch"]))
        flagged = set(R.loc[R.flagged, "epoch"])
        sc_rows.append(dict(
            scenario=att.name, attackers=len(att.attackers), attacked_transfers=len(a_tx),
            attacked_laundering=int(sel["laundering"].to_numpy()[a_tx].sum()) if len(a_tx) else 0,
            residual_items=int(R.residual.sum()), epochs=len(R), attacked_epochs=len(att_epochs),
            ours_epoch_detection=len(att_epochs & flagged) / len(att_epochs) if att_epochs else np.nan,
            ours_false_epochs=len(flagged - att_epochs),
            ours_item_recall=R.found.sum() / R.residual.sum() if R.residual.sum() else np.nan,
            ours_spurious=int(R.spurious.sum()),
            ours_complete_share=R.complete.mean(),
            totals_tx_detection=cell_hit.mean() if len(cell_hit) else np.nan,
            totals_false_cells=len(bad_cells - att_cells),
            ours_bytes_epoch=len(banks) * m * P.CELL_BYTES,
            totals_bytes_epoch=P.totals_bytes(att.books) / len(R),
            tags_bytes_epoch=P.TAG_BYTES * len(att.books) / len(R),
            pairs_revealed_epoch=len(pd.DataFrame({"a": att.books.bank, "c": att.books.cpty,
                                                   "e": att.books.epoch}).drop_duplicates()) / 2 / len(R),
            build_s_median=R.t_build_s.median(), decode_s_median=R.t_decode_s.median(),
            wall_s=time.time() - t0))
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in sc_rows[-1].items()}, flush=True)
    pd.DataFrame(ep_rows).to_parquet(OUT / "x2_epochs.parquet", index=False)
    pd.DataFrame(sc_rows).to_csv(OUT / "x2_scenarios.csv", index=False)
    (OUT / "x2_config.json").write_text(json.dumps(dict(members=n_members, m=m, kappa=kappa, mask_every=mask_every,
                                                        covered_transfers=len(sel), epoch_min=data.EPOCH_MIN)))


def x3_sizing(n_members: int = N_DEFAULT, trials: int = 40):
    """Omit d random rows from one busy epoch and decode with m cells."""
    sel, keys = data.covered_keys(n_members)
    banks = np.array(sorted(data.members(n_members)), dtype=np.int64)
    books = P.honest_books(sel, keys)
    busy = int(pd.Series(books.epoch).value_counts().index[0])
    b0 = books.take(books.epoch == busy)
    rng = np.random.default_rng(7)
    rows = []
    for d in (10, 30, 100, 300):
        for ratio in (1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.75, 2.0, 3.0):
            m = 3 * int(np.ceil(ratio * d / 3))
            for t in range(trials):
                drop = np.zeros(len(b0), bool)
                drop[rng.choice(len(b0), d, replace=False)] = True
                r, _, _ = P.run_epoch(b0.take(~drop), banks, m, busy, None, P.epoch_seed(busy, t))
                rows.append(dict(d=d, ratio=ratio, m=m, trial=t, flagged=r.flagged, complete=r.complete,
                                 recall=r.found / r.residual))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "x3_sizing.csv", index=False)
    print(df.groupby(["d", "ratio"])[["flagged", "complete", "recall"]].mean().round(3).unstack(0).to_string())
    print("threshold c3 =", threshold())


# --------------------------------------------------------------------------------------- benign mismatches
# Assumed rates (not in the data; varied in the sweep): the charge bearer of wires (deductions under SHA and BEN reach
# the payee's credited amount), the share of transfers returned, and the payee's booking lag.
DEDUCTED_WIRES = 0.8        # SHA + BEN
RETURNED = 1e-3
LAG_MIN = (1.0, 5.0, 30.0)  # mean payee booking lag (exponential), minutes
CLOSE_MIN = (0, 5, 15, 30, 60, 120)


def _benign_books(books: P.Books, sel: pd.DataFrame, fx: np.ndarray, rng, canonical: bool, lag: float,
                  close: float) -> tuple[P.Books, np.ndarray]:
    """Books under benign differences between the two witnesses. Naive canon: each side tags its own booked amount
    and currency and files the transfer under the epoch of its own booking time; a returned transfer is reversed
    (removed) by the payer. Canonical: canon(x) = (end-to-end reference, settlement amount and currency, value date):
    both sides tag the same fields and file under the value date's epoch, returns are new entries, and only a payee
    booking later than the epoch's close (epoch end + close minutes) leaves a one-sided record. Returns the books and,
    per covered transfer, whether it produced a benign discrepancy."""
    n = len(sel)
    minute = sel["minute"].to_numpy()
    wire = (sel["format"] == "Wire").to_numpy()
    booked = minute + (lag(rng, sel) if callable(lag) else rng.exponential(lag, n))
    payer_rows, payee_rows = np.arange(n), n + np.arange(n)
    b = books.take(np.arange(len(books)))
    b.keys = b.keys.copy()
    b.epoch = b.epoch.copy()
    keep = np.ones(len(b), bool)
    if canonical:
        late = booked >= (sel["epoch"].to_numpy() + 1) * data.EPOCH_MIN + close
        keep[payee_rows[late]] = False
        bad = late
    else:
        amount_diff = fx | (wire & (rng.random(n) < DEDUCTED_WIRES))
        alt = np.flatnonzero(amount_diff)
        b.keys[payee_rows[alt]] = data.fabricate_keys(sel["payer"].to_numpy()[alt], sel["payee"].to_numpy()[alt],
                                                      "benign-amount")
        slip = (booked // data.EPOCH_MIN).astype(np.int32)
        b.epoch[payee_rows] = slip
        returned = rng.random(n) < RETURNED
        keep[payer_rows[returned]] = False
        bad = amount_diff | (slip != sel["epoch"].to_numpy()) | returned
    return b.take(keep), bad


def x5_benign(n_members: int = N_DEFAULT, m: int = M_DEFAULT):
    """False discrepancies from benign differences, the closing delay that suppresses them, and alert precision when
    they mix with an insider's deletions."""
    sel, keys = data.covered_keys(n_members)
    t = data.transfers()
    cov = data.covered(t, data.members(n_members))
    if data.DATASET == "HI-Small":
        cur = pd.read_csv(data.RAW, usecols=["Payment Currency", "Receiving Currency"])
        fx = (cur["Payment Currency"] != cur["Receiving Currency"]).to_numpy()[cov]
    else:                                # only canonical configurations run, which do not use FX
        fx = np.zeros(int(cov.sum()), bool)
    banks = np.array(sorted(data.members(n_members)), dtype=np.int64)
    books = P.honest_books(sel, keys)
    L = sel["laundering"].to_numpy()
    insider = int(pd.Series(books.bank[L[books.tx]]).value_counts().index[0])
    rows = []
    configs = [("naive", lag, 0) for lag in LAG_MIN] + [("canonical", lag, c) for lag in LAG_MIN for c in CLOSE_MIN]
    if data.DATASET != "HI-Small":      # cross-dataset check: the operating points of the main text only
        configs = [("canonical", 5.0, c) for c in (0, 15, 30, 60)]
    for canon_, lag, close in configs:
        rng = np.random.default_rng(31)
        b, bad = _benign_books(books, sel, fx, rng, canon_ == "canonical", lag, close)
        for attack in (False, True):
            if attack:
                if canon_ != "canonical" or lag != 5.0:
                    continue
                a = P.targeted_laundering(b, L, insider)
                b_att, mal = a.books, a.attacked_tx
            else:
                b_att, mal = b, set()
            per = []
            for e, be in _epochs(b_att):
                tr = P.truth(be)
                r = dict(epoch=e, residual=len(tr))
                if canon_ == "canonical":
                    res, agg, _ = P.run_epoch(be, banks, m, e, None)
                    complete, k, s = agg.decode()
                    dec = {tuple(x.tolist()) for x in k}
                    mk = {tuple(x.tolist()) for x in keys[np.array(sorted(mal), dtype=np.int64)]} if mal else set()
                    r.update(complete=complete, decoded=len(dec), malicious=len(dec & mk))
                per.append(r)
            R = pd.DataFrame(per)
            row = dict(canon=canon_, lag_min=lag, close_min=close, attack=attack, covered=len(sel),
                       false_rate=float(bad.mean()), wire_share=float((sel["format"] == "Wire").mean()),
                       fx_share=float(fx.mean()), epochs=len(R), residual_mean=R.residual.mean(),
                       residual_p99=R.residual.quantile(0.99), residual_max=int(R.residual.max()),
                       epochs_flagged=float((R.residual > 0).mean()),
                       capacity=m / threshold())
            if "complete" in R:
                row.update(complete_share=float(R.complete.mean()), decoded=int(R.decoded.sum()))
                if attack:
                    row.update(malicious_total=len(mal), malicious_decoded=int(R.malicious.sum()),
                               alert_precision=R.malicious.sum() / max(1, R.decoded.sum()),
                               malicious_recall=R.malicious.sum() / max(1, len(mal)))
            rows.append(row)
            print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "x5_benign.csv", index=False)


def x4_collusion(n_members: int = N_DEFAULT, cmax: int = 30):
    """Greedy coalition (an attacker heuristic): add the member bank that hides the most extra laundering legs, i.e.
    covered legs whose payer and payee are both in the coalition. Legs, not value, drive the choice because a single
    synthetic transfer holds 61% of the dataset's laundering value."""
    sel, _ = data.covered_keys(n_members)
    L = sel[sel["laundering"]]
    t = data.transfers()
    total_n, total_v = int(t["laundering"].sum()), t.loc[t["laundering"], "usd"].sum()
    g = L.groupby(["payer", "payee"]).agg(n=("usd", "size"), v=("usd", "sum"))
    adj: dict[int, dict[int, list[float]]] = {}
    for (a, b), r in g.iterrows():
        for x, y in ((a, b), (b, a)):
            e = adj.setdefault(int(x), {}).setdefault(int(y), [0, 0.0])
            e[0] += r.n
            e[1] += r.v
    coal: set[int] = set()
    hid_n, hid_v = 0, 0.0
    rows = [dict(c=0, legs=0, legs_share_covered=0.0, legs_share_all=0.0, value_share_all=0.0)]
    for c in range(1, cmax + 1):
        best, gain = None, (-1, -1.0)
        for x, nb in adj.items():
            if x in coal:
                continue
            gn = sum(v[0] for y, v in nb.items() if y in coal)
            gv = sum(v[1] for y, v in nb.items() if y in coal)
            key = (gn, sum(v[0] for v in nb.values()))
            if key > gain:
                best, gain, bv = x, key, gv
        coal.add(best)
        hid_n += gain[0]
        hid_v += bv
        rows.append(dict(c=c, legs=hid_n, legs_share_covered=hid_n / len(L), legs_share_all=hid_n / total_n,
                         value_share_all=hid_v / total_v, bank=best))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "x4_collusion.csv", index=False)
    print(df.round(4).to_string())


def x4_exact(n_members: int = N_DEFAULT, sizes=(1, 2, 3, 5, 10, 15, 20, 30), limit_s: float = 300):
    """The coalition optimum: max sum_e n_e z_e subject to z_e <= x_a, z_e <= x_b for every bank pair e = (a, b) with
    n_e covered laundering legs, sum_a x_a <= c, x binary (a weighted densest-c-subgraph problem), solved with HiGHS.
    When the time limit stops the solver, the dual bound certifies how far the best coalition found can be from the
    optimum."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix
    sel, _ = data.covered_keys(n_members)
    L = sel[sel["laundering"]]
    a, b = np.minimum(L.payer, L.payee).to_numpy(), np.maximum(L.payer, L.payee).to_numpy()
    g = pd.DataFrame({"a": a, "b": b}).value_counts().reset_index(name="n")
    nodes = np.unique(np.r_[g.a, g.b])
    ia, ib = np.searchsorted(nodes, g.a), np.searchsorted(nodes, g.b)
    V, E = len(nodes), len(g)
    # variables: x (V), z (E); constraints z_e - x_a <= 0, z_e - x_b <= 0, sum x <= c
    r = np.r_[np.arange(E), np.arange(E), E + np.arange(E), E + np.arange(E)]
    cidx = np.r_[V + np.arange(E), ia, V + np.arange(E), ib]
    val = np.r_[np.ones(E), -np.ones(E), np.ones(E), -np.ones(E)]
    link = coo_matrix((val, (r, cidx)), shape=(2 * E, V + E))
    gpath = OUT / "x4_collusion.csv"
    greedy = pd.read_csv(gpath).set_index("c")["legs"] if gpath.exists() else pd.Series(dtype=float)
    rows = []
    for c in sizes:
        t0 = time.time()
        cons = [LinearConstraint(link, -np.inf, 0), LinearConstraint(np.r_[np.ones(V), np.zeros(E)][None, :], 0, c)]
        res = milp(-np.r_[np.zeros(V), g.n.to_numpy(float)], constraints=cons, bounds=Bounds(0, 1),
                   integrality=np.r_[np.ones(V), np.zeros(E)], options=dict(time_limit=limit_s, mip_rel_gap=1e-6))
        best = -res.fun if res.x is not None else np.nan
        bound = -res.mip_dual_bound if getattr(res, "mip_dual_bound", None) is not None else np.nan
        rows.append(dict(c=c, greedy=greedy.get(c, np.nan), optimum=best, bound=bound, optimal=res.status == 0,
                         share_covered=best / len(L), bound_share=bound / len(L), seconds=time.time() - t0,
                         banks_with_legs=V, pairs=E))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "x4_exact.csv", index=False)


def x12_scale(sizes=(16, 100, 500, 1000), lag: float = 5.0, close: float = 15.0, ratio: float = 1.5):
    """Per-epoch volume, entries per bank and benign residual at several consortium sizes, and the sketch size that
    decodes the benign residual of the 99th-percentile epoch at m = ratio * |D^e| (X3: complete in most epochs)."""
    t = data.transfers()
    rows = []
    for n in sizes:
        sel, keys = data.covered_keys(n)
        books = P.honest_books(sel, keys)
        rng = np.random.default_rng(31)
        b, bad = _benign_books(books, sel, np.zeros(len(sel), bool), rng, True, lag, close)
        per = pd.Series(sel["epoch"].to_numpy()).value_counts()
        res = pd.Series(sel["epoch"].to_numpy()[bad]).value_counts().reindex(per.index, fill_value=0)
        active = pd.DataFrame({"e": books.epoch, "b": books.bank}).drop_duplicates().groupby("e").size()
        d99 = float(res.quantile(0.99))
        rows.append(dict(members=n, covered=len(sel), epochs=len(per), covered_epoch_mean=per.mean(),
                         covered_epoch_max=int(per.max()), entries_bank_epoch=2 * len(sel) / (n * len(per)),
                         active_banks_epoch=active.mean(), benign_rate=float(bad.mean()),
                         residual_mean=res.mean(), residual_p99=d99, residual_max=int(res.max()),
                         m_needed=max(3, 3 * int(np.ceil(ratio * d99 / 3))), mask_edges=len(P.mask_pairs(n, KAPPA)),
                         lag_min=lag, close_min=close))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "x12_scale.csv", index=False)


# ------------------------------------------------------------------------------- X5b heavy-tailed booking lag
HISMALL_START_WEEKDAY = 3   # 2022-09-01 00:00, the first minute of HI-Small, is a Thursday (Monday = 0)
CLOSE_TAIL = (15, 60, 240, 1440, 4320)


def _next_open(t: np.ndarray, open_h: int, close_h: int, weekday0: int = HISMALL_START_WEEKDAY) -> np.ndarray:
    """Earliest local minute >= t inside business hours (Monday-Friday, open_h:00 to close_h:00)."""
    cur = t.astype(np.int64).copy()
    out = cur.copy()
    pending = np.ones(len(cur), bool)
    for _ in range(8):                       # at most one night plus a weekend
        day = np.floor_divide(cur, 1440)
        mod = cur - day * 1440
        work = (weekday0 + day) % 7 < 5
        inside = pending & work & (mod >= open_h * 60) & (mod < close_h * 60)
        out[inside] = cur[inside]
        pending &= ~inside
        before = pending & work & (mod < open_h * 60)
        out[before] = (day * 1440 + open_h * 60)[before]
        pending &= ~before
        if not pending.any():
            break
        cur = np.where(pending, (day + 1) * 1440, cur)
    return out


def lag_models() -> dict:
    """Payee booking lag in minutes. Every model has a mean of 5 minutes for straight-through bookings; they differ
    in the tail. exponential: the model of the main experiment. lognormal: sigma 1.5 (median 1.6 min). lomax: Pareto
    type II with shape 1.5 (infinite variance). operations: 95% straight-through (lognormal, sigma 1); 5% need manual
    repair, which waits for the payee bank's business hours (Monday-Friday 08:00-18:00 in its own time zone, an
    offset of -8 to +9 hours fixed per bank) and then takes an exponential time with mean 60 minutes, so that
    late bookings are correlated through time zones, nights and the weekend."""
    def exponential(rng, sel):
        return rng.exponential(5.0, len(sel))

    def lognormal(rng, sel, s=1.5):
        return rng.lognormal(np.log(5.0) - s * s / 2, s, len(sel))

    def lomax(rng, sel, a=1.5):
        return 5.0 * (a - 1) * rng.pareto(a, len(sel))        # numpy's pareto is Lomax with unit scale

    def operations(rng, sel, stp=0.95, repair=60.0):
        n = len(sel)
        lag = rng.lognormal(np.log(5.0) - 0.5, 1.0, n)
        manual = rng.random(n) >= stp
        banks, inv = np.unique(sel["payee"].to_numpy(), return_inverse=True)
        tz = np.random.default_rng(97).integers(-8, 10, len(banks))[inv] * 60
        t = sel["minute"].to_numpy()[manual] + tz[manual]        # payee-local minutes
        lag[manual] = (_next_open(t, 8, 18) - t) + rng.exponential(repair, int(manual.sum()))
        return lag
    return {"exponential": exponential, "lognormal": lognormal, "lomax": lomax, "operations": operations}


def x5b_lagtail(n_members: int = N_DEFAULT, m: int = M_DEFAULT, models=None, max_doublings: int = 5):
    """Sensitivity of false discrepancies, decoding and alert precision to the tail of the booking lag. Canonical
    fields; an epoch is closed `close` minutes after its end; an insider at the bank with the most laundering legs
    deletes them all. An epoch that does not decode is re-published with twice the cells and a fresh seed, as the
    protocol prescribes, up to max_doublings times."""
    sel, keys = data.covered_keys(n_members)
    banks = np.array(sorted(data.members(n_members)), dtype=np.int64)
    books = P.honest_books(sel, keys)
    L = sel["laundering"].to_numpy()
    insider = int(pd.Series(books.bank[L[books.tx]]).value_counts().index[0])
    lm = lag_models()
    rows = []
    for name in (models or lm):
        fn = lm[name]
        lag = fn(np.random.default_rng(31), sel)
        stats = dict(lag_median=float(np.median(lag)), lag_mean=float(lag.mean()), lag_p99=float(np.quantile(lag, .99)),
                     lag_p999=float(np.quantile(lag, .999)), lag_over_60=float((lag > 60).mean()),
                     lag_over_1440=float((lag > 1440).mean()))
        for close in CLOSE_TAIL:
            t0 = time.time()
            rng = np.random.default_rng(31)
            b, bad = _benign_books(books, sel, np.zeros(len(sel), bool), rng, True, fn, close)
            a = P.targeted_laundering(b, L, insider)
            mal = np.array(sorted(a.attacked_tx), dtype=np.int64)
            mk = {tuple(x.tolist()) for x in keys[mal]}
            per = []
            for e, be in _epochs(a.books):
                mm, att = m, 0
                while True:
                    r, agg, _ = P.run_epoch(be, banks, mm, e, None, attempt=att)
                    if r.complete or att >= max_doublings:
                        break
                    mm, att = 2 * mm, att + 1
                _, k, _ = agg.decode()
                dec = {tuple(x.tolist()) for x in k}
                per.append(dict(epoch=e, residual=r.residual, complete=r.complete, attempts=att, m=mm,
                                decoded=len(dec), malicious=len(dec & mk), first_complete=att == 0 and r.complete))
            R = pd.DataFrame(per)
            row = dict(model=name, close_min=close, covered=len(sel), false_rate=float(bad.mean()),
                       epochs=len(R), residual_mean=R.residual.mean(), residual_p99=R.residual.quantile(.99),
                       residual_max=int(R.residual.max()), complete_first=float(R.first_complete.mean()),
                       complete_final=float(R.complete.mean()), republished=float((R.attempts > 0).mean()),
                       m_max=int(R.m.max()), decoded=int(R.decoded.sum()), malicious_total=len(mal),
                       malicious_decoded=int(R.malicious.sum()),
                       alert_precision=R.malicious.sum() / max(1, R.decoded.sum()),
                       malicious_recall=R.malicious.sum() / max(1, len(mal)), wall_s=time.time() - t0, **stats)
            rows.append(row)
            print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
            tag = "_".join(models) if models else "all"
            pd.DataFrame(rows).to_csv(OUT / f"x5b_lagtail_{tag}.csv", index=False)


# ------------------------------------------------------------------- X13 completeness of the monitoring feed
def _record_keys(idx: np.ndarray, label: str) -> np.ndarray:
    """Keys of single-bank records (stand-ins for a MAC under the bank's own key; only residual records are keyed,
    because every other record cancels exactly between the two sketches)."""
    out = np.empty((len(idx), 4), np.uint64)
    for j, i in enumerate(idx.tolist()):
        out[j] = np.frombuffer(hashlib.blake2b(f"{data.DATASET}|{label}|{i}".encode(), digest_size=32).digest(),
                               np.uint64)
    return out


def x13_feed(m: int = M_DEFAULT, max_doublings: int = 8, seed: int = 13):
    """Experiment VIII: the books of record against the bank's own transaction-monitoring (TXM) feed. Each record is
    one side of a transfer at one bank, on-us transfers included (two records at the same bank). The core system
    commits its epoch book, the feed commits what it ingested, and the difference sketch Sk(core) - Sk(feed) per bank
    and hourly epoch decodes the records the feed lacks (+1) or holds in altered form (-1). By linearity the
    difference equals the sketch of the residual records alone, so only bank-epochs with a residual are sketched;
    all others are exactly zero. Baseline: per bank-epoch control totals (record count and amount)."""
    t = data.transfers()
    n = len(t)
    bank = np.r_[t.payer.to_numpy(), t.payee.to_numpy()]
    tx = np.r_[np.arange(n), np.arange(n)]
    epoch = np.r_[t.epoch.to_numpy(), t.epoch.to_numpy()]
    fmt = np.r_[t["format"].to_numpy(), t["format"].to_numpy()]
    L = np.r_[t.laundering.to_numpy(), t.laundering.to_numpy()]
    onus = np.r_[(t.payer == t.payee).to_numpy(), (t.payer == t.payee).to_numpy()]
    rec = np.arange(2 * n)
    rng = np.random.default_rng(seed)
    lb = pd.Series(bank[L]).value_counts()
    bstar = int(lb.index[0])                                       # the bank with the most laundering records
    fstar = pd.Series(fmt[L & (bank == bstar)]).value_counts().index[0]
    busiest = int(pd.Series(bank).value_counts().index[0])
    top = pd.Series(bank).value_counts().index[:1000].to_numpy()
    ou = pd.Series(bank[L & onus]).value_counts()                  # the bank with the most on-us laundering records
    bonus = int(ou.index[0]) if len(ou) else int(pd.Series(bank[onus]).value_counts().index[0])

    def scen():
        yield "exclude_format", f"bank {bstar}: {fstar} excluded", (bank == bstar) & (fmt == fstar), None
        yield "exclude_onus", f"bank {bonus}: on-us excluded", (bank == bonus) & onus, None
        for p in (1e-4, 1e-3):
            yield f"etl_loss_{p:g}", f"all banks: random loss p={p:g}", rng.random(2 * n) < p, None
        miss = np.zeros(2 * n, bool)
        for b in rng.choice(top, 10, replace=False):
            ep_b = np.unique(epoch[bank == b])
            e0 = int(rng.choice(ep_b))
            miss |= (bank == b) & (epoch >= e0) & (epoch < e0 + 6)
        yield "missed_batch", "10 banks: one 6-hour load missed", miss, None
        alt = (bank == busiest) & (rng.random(2 * n) < 0.01)
        yield "mapping_error", f"bank {busiest}: 1% counterparty account mis-mapped", None, alt

    rows = []
    for name, desc, missing, altered in scen():
        t0 = time.time()
        missing = np.zeros(2 * n, bool) if missing is None else missing
        altered = np.zeros(2 * n, bool) if altered is None else altered
        aff = missing | altered
        df = pd.DataFrame({"bank": bank[aff], "epoch": epoch[aff], "rec": rec[aff], "alt": altered[aff]})
        groups = df.groupby(["bank", "epoch"], sort=False)
        flagged = first = final = found = res_total = att_max = m_max = 0
        L_found = 0
        for (b, e), g in groups:
            r = g.rec.to_numpy()
            alt = g.alt.to_numpy()
            k_core = _record_keys(r, "core")
            k_feed = _record_keys(r[alt], "feed")                  # altered records: the feed holds another key
            keys_ = np.r_[k_core, k_feed]
            signs = np.r_[np.ones(len(r), np.int64), -np.ones(alt.sum(), np.int64)]
            truth = {tuple(k.tolist()): int(s) for k, s in zip(keys_, signs)}
            res_total += len(truth)
            mm, a = m, 0
            while True:
                sk = Sketch.empty(mm, P.epoch_seed(int(e) * 100003 + int(b) % 100003, a)).insert(keys_, signs)
                ok, dk, ds = sk.decode()
                if a == 0:
                    flagged += not sk.is_zero()
                    first += ok
                if ok or a >= max_doublings:
                    break
                mm, a = 2 * mm, a + 1
            final += ok
            att_max, m_max = max(att_max, a), max(m_max, mm)
            hits = [truth.get(tuple(k.tolist())) == int(s) for k, s in zip(dk, ds)]
            found += sum(hits)
            core_hit = {tuple(k.tolist()) for k, s in zip(dk, ds) if s == 1}
            L_found += sum(1 for k, i in zip(k_core, r) if L[i] and tuple(k.tolist()) in core_hit)
        G = max(1, groups.ngroups)
        # control totals: count and amount per bank-epoch; a mis-mapped account keeps both
        totals_flagged = df[~df.alt].groupby(["bank", "epoch"]).ngroups
        rows.append(dict(scenario=name, description=desc, records=int(aff.sum()),
                         laundering_records=int(L[aff].sum()), onus_share=float(onus[aff].mean()) if aff.any() else 0,
                         bank_epochs=G, sketch_flagged=flagged / G, decoded_at_m=first / G, decoded_final=final / G,
                         max_attempts=att_max, m_max=m_max, items=res_total, items_localised=found / res_total,
                         laundering_localised=L_found / max(1, int(L[aff].sum())),
                         totals_flagged=totals_flagged / G, wall_s=time.time() - t0))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "x13_feed.csv", index=False)


def zk_sizes():
    """Binding-circuit constraints (gadget model) at the sketch sizes that re-publication reaches."""
    from .zk import circuit as C
    rows = []
    for m in (192, 384, 768, 1536, 3072):
        for n in (64, 256):
            c = C.count(n, m, KAPPA)
            rows.append(dict(m=m, n=n, kappa=KAPPA, constraints=sum(c.values()), masks=c["masks"]))
    pd.DataFrame(rows).to_csv(RESULTS / "paper2" / "zk_sizes.csv", index=False)
    print(pd.DataFrame(rows).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", nargs="+", choices=["x1", "x2", "x3", "x4", "x4exact", "x5", "x5b", "x12", "x13", "zk"])
    ap.add_argument("--members", type=int, default=N_DEFAULT)
    ap.add_argument("--models", nargs="*", default=None, help="x5b: lag models (default: all)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    _low_priority()
    for e in a.exp:
        t = time.time()
        {"x1": x1_coverage, "x2": lambda: x2_detection(a.members), "x3": lambda: x3_sizing(a.members),
         "x4": lambda: x4_collusion(a.members), "x4exact": lambda: x4_exact(a.members),
         "x5": lambda: x5_benign(a.members), "x5b": lambda: x5b_lagtail(a.members, models=a.models),
         "x12": x12_scale, "x13": x13_feed, "zk": zk_sizes}[e]()
        print(f"{e} done in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()

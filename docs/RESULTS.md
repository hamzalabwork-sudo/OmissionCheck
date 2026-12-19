# OmissionCheck results

[Project overview](../README.md) · [Reproduce the experiments](REPRODUCING.md) · [Raw results](../results/paper2/)

**Coverage** tells us which payments have two participating banks. **Detection** flags a mismatch. **Recovery** requires a bank to supply the original record for a decoded transfer tag.

## Coverage and detection

The experiments use synthetic IBM AML transfers. For each dataset the consortium consists of the 1,000 busiest banks. A transfer qualifies when the payer and payee are different consortium members. The [data loader](../omission/data.py) creates a common representation for both records, including a rank for otherwise identical rows. Independent banks would need to agree on identifiers, field formats and booking times.

| Measure | [HI-Small](../results/paper2/x2_scenarios.csv) | [LI-Small](../results/paper2/datasets/LI-Small/x2_scenarios.csv) | [HI-Medium](../results/paper2/datasets/HI-Medium/x2_scenarios.csv) |
|---|---:|---:|---:|
| All transfers | 5,078,345 | 6,924,049 | 31,898,238 |
| Transfers with two participating banks | 3,679,353 | 4,438,497 | 9,813,539 |
| Share of laundering transfers covered | 84.5% | 78.4% | 46.2% |
| Clean hours flagged | 0 / 382 | 0 / 314 | 0 / 598 |
| Single-bank deletions located | 1,023 / 1,023 | 1,188 / 1,188 | 3,570 / 3,570 |
| Alert precision after 60 min of waiting¹ | 99.6% | 100% | 100% |

¹ This row uses exponential booking delays with a five-minute mean. Each deletion count sums five separate trials in which an insider at one bank deletes that bank's covered laundering records. The same transfer can appear in more than one trial.

In [HI-Small](../results/paper2/x1_coverage.csv), the busiest 10 banks together cover 1.5% of laundering transfers. The busiest 50 cover 10.1%. All remaining sections use HI-Small unless otherwise stated.

### What a discrepancy tells the auditor

- **Substitutions.** When a bank replaced 1,200 payments with different records for the same amounts and counterparties, the [check](../results/paper2/x2_scenarios.csv) located all 1,200 originals and all 1,200 replacements. Per-pair counts and totals still balanced.
- **Collusion.** Two banks jointly removed 47 transfers without leaving a discrepancy. The [optimal ten-bank coalition](../results/paper2/x4_exact.csv) could hide 208 of 4,372 covered laundering transfers (4.8%).
- **Capacity.** With 1% random record loss, a sketch with 192 cells flagged every affected hour but decoded only 13.0% of unmatched items. The [sizing experiment](../paper2/figures/F2_sizing.png) measures how often decoding finishes at each capacity.

### Booking delays

A payment that arrives late can look like a deletion. The experiment mixes simulated delays with 566 deliberate deletions and varies how long banks wait after the hour ends. **Precision** is the share of decoded alerts caused by those deletions.

| Delay model | 15 minutes | 1 hour | 1 day | 3 days |
|---|---:|---:|---:|---:|
| [Exponential](../results/paper2/x5b_lagtail_exponential_lognormal.csv) | 4.1% | 99.6% | 100% | 100% |
| [Lognormal](../results/paper2/x5b_lagtail_exponential_lognormal.csv) | 0.8% | 3.7% | 97.9% | 100% |
| [Lomax](../results/paper2/x5b_lagtail_lomax_operations.csv) | 1.0% | 3.2% | 66.7% | 90.4% |
| [Business-hour repairs](../results/paper2/x5b_lagtail_lomax_operations.csv) | 0.3% | 0.4% | 1.6% | 100% |

The first three models have the same five-minute mean. Delays in the business-hour simulation can extend across weekends. Recall stayed at or above 95.4% across the tested closing times.

### Publication and retries

The [publication experiments](../paper2/generated/t_attacks.tex) examine the order of commitments, publication and the effect of absent banks. In the fixed-function comparison, one omission and 157 fabricated entries produced a zero sum. When banks committed before the ledger supplied the seed, all [1,000 trials](../results/paper2/x9_decoy.json) flagged the discrepancy. Full decoding took at most two retries.

When a larger sketch is unavailable, banks can split the transfers across several smaller sketches. The [partitioning simulation](../omission/x14_partition.py) used 200 random trials per configuration. [Partitioned retries](../results/paper2/x14_partition.csv) succeeded in 80.5–99.0% of trials at 2.56 cells per discrepancy and 97.5–100% at 5.12 or more. Partitioning could require two to four times as many cells as a single larger sketch.

## Ledger experiments

The [ledger client](../omission/chain.py) compares the decoded result against the discrepancies injected in each hour. An exact match requires every expected entry with the correct sign and no extra entries.

| Ledger | Banks | Exact matches | Publication modes |
|---|---:|---:|---|
| Hyperledger Besu QBFT | 16 | 20 / 20 | Publish, commit |
| Clique | 16 | 30 / 30 | Accumulate, publish, commit |
| Ethereum proof-of-stake devnet | 16 | 3 / 3 | Publish |
| Live PureChain | 16 | 6 / 6 | Accumulate, publish |
| Hyperledger Besu QBFT | 100 | 16 / 16 | Accumulate, publish, commit |

The [16-bank runs](../results/paper2/chain/) matched all 59 hourly samples. The [100-bank runs](../results/paper2/chain_B100/) used the same 192-cell sketches. The two commitments together cost 114,749 gas per bank per hour at the reported medians. Publishing or storing sketches adds a separate cost.

The [contract](../contracts/OmissionOracle.sol) sums sketches in storage in accumulate mode. In publish mode a reader reconstructs the sum from transaction data. In commit mode members exchange sketches off chain and one member posts the sum.

[Gas by mode](../paper2/generated/t_chain.tex) · [Settlement times](../paper2/generated/t_ledgers.tex) · [Per-bank timings](../results/paper2/x7_bench.json) · [Scale](../results/paper2/x12_scale.csv)

## Zero-knowledge proof

A separate [Groth16 circuit](../omission/zk/circuits/sketch_binding.circom) checks whether a bank's masked summary follows from the book it committed. It uses a [field-based sketch](../omission/zk/fsketch.py). The ledger runs above use the [XOR-based sketch](../omission/iblt.py) and do not invoke the Groth16 verifier.

| Padded entries | Compiled constraints | Proving time | Peak memory | Verification transaction |
|---:|---:|---:|---:|---:|
| 64 | 470,551 | 28.6 s | 4.3 GiB | 407,917 gas |
| 256 | 740,503 | 57.5 s | 6.4 GiB | 407,905 gas |

A 256-entry book fits 99.4% of active bank-hours in the study. Each encoded proof occupies 256 bytes. The local single-contributor setup was used for timing only. The protocol simulations also use stand-ins for key agreement and mask generation. The [microbenchmarks](../omission/bench.py) time those primitives separately.

[Proving measurements](../paper2/zk/prove_results.json) · [Verifier transactions](../paper2/zk/verifier_gas_real.json) · [Book sizes](../paper2/zk/zk_macros.tex)

## AML case study

In the [20-bank scenario](../omission/x_aml.py), insiders at the banks with the most test-period laundering records remove 776 records affecting 676 transfers. The pooled monitor requires both records for an interbank transfer. A missing laundering transfer counts as a false negative.

| Pooled monitor | Seeds | Clean F1 | After deletion | After recovery |
|---|---:|---:|---:|---:|
| Multi-GIN+EU | 5 | 58.0 ± 3.6 | 38.2 ± 3.1 | 52.9 ± 3.6 |
| Multi-PNA+EU | 3 | 66.2 ± 4.4 | 43.3 ± 3.2 | 60.4 ± 4.3 |

Values are percentages, reported as mean ± standard deviation across training seeds at a threshold of 0.5. The average paired F1 losses were 19.8 ± 0.8 and 22.9 ± 1.6 percentage points. DropEdge and omission-aware training still lost 17.4 ± 0.3 and 20.3 ± 0.6 points, respectively.

- **Did deletion affect other transfers?** On laundering transfers that remained visible, pooled Multi-GIN recall moved from 62.5% to 62.7% in the three-seed comparison. Across individual runs, the largest recall change on these transfers or on [those sharing an account with a deleted transfer](../paper2/generated/t_spill.tex) was [3.7 percentage points](../paper2/generated/macros.tex).
- **What could be restored?** The bank holding the matching tag supplied the payment details. The [20-bank trial](../results/paper2/aml/x8b_global_gin_standard_s0.csv) restored 499 of 776 deleted records. Across [all Multi-GIN recovery runs](../results/paper2/aml/), 73.5% of deleted record instances were restored and none were restored incorrectly. This percentage includes repeated scenarios and seeds.

[Case study table](../paper2/generated/t_amlcase.tex) · [Training variants](../paper2/generated/t_aml.tex) · [Hourly verification](../paper2/generated/t_stream.tex)

### Checking one bank's monitoring feed

A bank can compare its source ledger with the records its transaction monitor received, including transfers between its own accounts. The [feed simulation](../results/paper2/x13_feed.csv) located all affected records across six injected error scenarios, using larger sketches when needed. In one scenario, 4,421 records had the wrong counterparty account. Counts and amounts stayed the same, so neither control flagged the error.

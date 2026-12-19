<p align="center">
  <img src="docs/omissioncheck-icon.svg" alt="OmissionCheck" width="120">
</p>

<p align="center">
  <a href="paper2/figures/F1_design.pdf"><img src="https://img.shields.io/badge/Protocol-Design-2563eb?logo=readthedocs&amp;logoColor=white" alt="Protocol design (PDF)"></a>
  <a href="https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml"><img src="https://img.shields.io/badge/IBM_AML-Dataset-eaa900?logo=kaggle&amp;logoColor=white" alt="IBM AML dataset on Kaggle"></a>
  <a href="docs/RESULTS.md"><img src="https://img.shields.io/badge/Experiments-Results-0d9488?logo=github&amp;logoColor=white" alt="Experimental results"></a>
  <a href="docs/REPRODUCING.md"><img src="https://img.shields.io/badge/Python-Reproduce-7557c2?logo=python&amp;logoColor=white" alt="Reproduce the study"></a>
</p>

# When the Ledger Is Silent: Blockchain Co-Commitment That Makes Omissions in Interbank Books Evident Without Disclosing the Books

> Zhe Zhang<sup>a</sup>, Jing Yan<sup>b</sup>, Sageer Shehu Dangado<sup>c</sup>, Anthony Uchenna Eneh<sup>d,1</sup>, [Hamza Ibrahim](https://github.com/hamzalabwork-sudo)<sup>d,1,∗</sup>
>
> <sup>a</sup> Liaoning Finance and Trade College, Huludao, 125105, Liaoning Province, China<br>
> <sup>b</sup> Office of Research Affairs, Liaoning Finance and Trade College, Huludao, 125105, Liaoning Province, China<br>
> <sup>c</sup> Department of Business Administration, Faculty of Economics, Administrative and Social Sciences, Doğuş University, Istanbul, Türkiye<br>
> <sup>d</sup> Department of IT Convergence Engineering, Kumoh National Institute of Technology, Gumi 39177, South Korea<br>
>
> <sup>1</sup> Anthony Uchenna Eneh and Hamza Ibrahim contributed equally to this work.<br>
> <sup>∗</sup> Corresponding author
>
> **OmissionCheck** lets banks compare payment records without sharing their books. Each bank commits to its records on a blockchain and publishes a masked summary. Matching payments cancel out, leaving discrepancies for review.
>
> - 🏦 **Reconciliation** identifies individual transfers even when counts and amounts balance.
> - 🔒 **Zero-knowledge proofs** link a bank's summary to its committed records.
> - 🔎 **Anti-money laundering (AML)** monitors can recover records from the bank that kept a copy.

## 📦 What's included

- [x] [Python protocol](omission/protocol.py) and [OmissionOracle smart contract](contracts/OmissionOracle.sol)
- [x] [Zero-knowledge circuit](omission/zk/circuits/sketch_binding.circom) and [proof benchmarks](paper2/zk/)
- [x] [Experiments on four ledgers](results/paper2/chain/) and [100-bank Besu runs](results/paper2/chain_B100/)
- [x] [AML case study](omission/x_aml.py), [saved results](results/paper2/) and [figures](paper2/figures/)

## 🚀 Quick start

Print the study's comparison tables from the saved results with Python 3.13 and pandas. This step runs without a blockchain, GPU or dataset download.

```bash
git clone https://github.com/hamzalabwork-sudo/OmissionCheck.git
cd OmissionCheck
python -m venv .venv
source .venv/bin/activate  # PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install pandas
python -m omission.rev_tables
```

To run the experiments from scratch, follow the [installation guide](docs/REPRODUCING.md#installation).

## 🏦 How it works

Suppose Bank A sends two payments to Bank B. Bank B records only the first.

| Payment | Bank A pays | Bank B receives | Combined result |
|---|---:|---:|---|
| First | +1 | −1 | 0 · Records match |
| Second | +1 | — | +1 · Only A recorded it |

With **counterparty co-commitment**, each bank commits to a Merkle root of its books before the ledger supplies a fresh seed. Banks use that seed to build signed summaries called [invertible Bloom lookup tables](omission/iblt.py). They mask the summaries, commit to them and then reveal them.

The masks and matching entries cancel in the sum. Decoding the remainder gives the bank pair, a transfer tag and the side that recorded it. A missing entry can also mean a late booking. If both banks omit a payment, neither contributes evidence of it.

[Protocol sequence (PDF)](paper2/figures/F4_protocol.pdf) · [Ledger experiments](docs/REPRODUCING.md#ledger-experiments) · [Zero-knowledge proof](docs/REPRODUCING.md#zero-knowledge-proof)

## 📊 Results

For each synthetic [IBM AML](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml) dataset, the 1,000 busiest banks form a consortium. **Coverage** is the share of labelled laundering transfers between two members. The deletion counts combine five separate single-bank trials per dataset.

| Dataset | Transfers | Coverage | Deletions located |
|---|---:|---:|---:|
| [HI-Small](results/paper2/x2_scenarios.csv) | 5,078,345 | 84.5% | 1,023 / 1,023 |
| [LI-Small](results/paper2/datasets/LI-Small/x2_scenarios.csv) | 6,924,049 | 78.4% | 1,188 / 1,188 |
| [HI-Medium](results/paper2/datasets/HI-Medium/x2_scenarios.csv) | 31,898,238 | 46.2% | 3,570 / 3,570 |

On HI-Small, OmissionCheck flagged **0 of 382** clean hourly periods and located **all 1,200** same-amount substitutions. Comparing counts and amounts between each pair of banks missed every substitution.

The [booking-delay experiments](docs/RESULTS.md#booking-delays) show why timing matters. When banks waited an hour to close their books, the share of alerts caused by actual deletions ranged from **0.4% to 99.6%** across delay models.

[Full results and limitations](docs/RESULTS.md) · [Run the protocol experiments](docs/REPRODUCING.md#protocol-experiments)

## 🔎 AML case study

What happens when insiders remove evidence before a graph model sees it? In the 20-bank experiment, the pooled monitor requires both records for an interbank transfer. Each missing laundering transfer counts as a false negative.

| Pooled monitor | Clean F1 | After deletion | After recovery |
|---|---:|---:|---:|
| Multi-GIN+EU · 5 seeds | 58.0% | 38.2% | 52.9% |
| Multi-PNA+EU · 3 seeds | 66.2% | 43.3% | 60.4% |

For the laundering transfers that remained visible, Multi-GIN recall barely changed, from 62.5% to 62.7%. Most of the loss came from missing evidence.

[Model results](paper2/generated/t_amlcase.tex) · [Recall on remaining transfers](paper2/generated/t_spill.tex) · [Run the case study](docs/REPRODUCING.md#aml-case-study)

## 🔗 Related projects

- [IBM Multi-GNN](https://github.com/IBM-Labs/Multi-GNN) provides the graph models used in the AML case study.
- [Circom](https://github.com/iden3/circom) and [snarkjs](https://github.com/iden3/snarkjs) compile the circuit and generate Groth16 proofs in a separate experiment.

## 📜 License

The code is available under the [MIT License](LICENSE). The [IBM AML dataset](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml) and [PureChain client](https://github.com/gieworld/purechain_testnet/releases/tag/v1.0.1) are distributed separately under their own terms.

## 📝 Citation

### Research paper

```bibtex
@unpublished{zhangLedgerSilent,
  title  = {When the Ledger Is Silent: Blockchain Co-Commitment That Makes
            Omissions in Interbank Books Evident Without Disclosing the Books},
  author = {Zhang, Zhe and Yan, Jing and Dangado, Sageer Shehu and
            Eneh, Anthony Uchenna and Ibrahim, Hamza},
  note   = {Manuscript}
}
```

### Software

To cite the software, use [CITATION.cff](CITATION.cff) or the BibTeX entry below.

```bibtex
@software{ibrahim2026omissioncheck,
  author  = {Ibrahim, Hamza},
  title   = {{OmissionCheck}: Making Omissions in Interbank Books Evident
             on a Blockchain Without Disclosing the Books},
  year    = {2026},
  version = {1.2.0},
  url     = {https://github.com/hamzalabwork-sudo/OmissionCheck}
}
```

## 📬 Contact

For questions about the protocol or help reproducing a result, [open an issue](https://github.com/hamzalabwork-sudo/OmissionCheck/issues/new).

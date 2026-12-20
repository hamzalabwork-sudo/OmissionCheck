# Reproducing OmissionCheck

[Project overview](../README.md) · [Results and limitations](RESULTS.md)

Run the Bash commands below from the repository root. Use a fresh clone for experiments because the scripts write to the same paths as the published results.

## Installation

For a quick check, use Python 3.13 and pandas. [`omission.rev_tables`](../omission/rev_tables.py) reads the included CSV and JSON files and prints the booking-delay, cross-dataset, monitoring-feed, partitioning and Besu tables.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install pandas
python -m omission.rev_tables
```

For the protocol and ledger runs, continue in the same environment. Install the [dependencies](../requirements.txt) first and then Web3. See the [environment snapshot](../requirements.lock.txt) for the versions used in the study.

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps web3==6.20.4
```

The [download script](../scripts/get_data.py) gets the [synthetic IBM AML dataset](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml) from Kaggle. The first command extracts HI-Small, the default dataset. The second reuses the archive for the cross-dataset runs.

```bash
python scripts/get_data.py ibm_aml
python scripts/get_data.py ibm_aml_extra
```

The [loader](../omission/data.py) reads `data/raw/ibm_aml/HI-Small_Trans.csv` and caches transfers and keys in `data/processed/`.

## Protocol experiments

The [experiment runner](../omission/run.py) uses the 1,000 busiest banks and 192 cells per sketch by default. Use `python -m omission.run x1` for the coverage table alone. The full sequence below also measures detection, sketch sizing, collusion, booking discrepancies and scale.

```bash
python -m omission.run x1 x2 x3 x4 x4exact x5 x12
python -m omission.attacks decoy lastmover dropout
python -m omission.bench
```

Run the four booking-delay models in the two groups below to match the saved filenames. The reporting script combines every `x5b_lagtail_*.csv` file, so an additional all-model run would duplicate rows.

```bash
python -m omission.run x5b --models exponential lognormal
python -m omission.run x5b --models lomax operations
python -m omission.run x13 zk       # Monitoring-feed errors and circuit sizes
python -m omission.x14_partition   # Partitioned versus whole-sketch retries
```

For the two other datasets, run the same checks and record each dataset's size. The commands write to [results/paper2/datasets/](../results/paper2/datasets/).

```bash
for dataset in LI-Small HI-Medium
do
  OMISSION_DATASET="$dataset" python -m omission.run x1 x4 x4exact x5 x2 &&
  OMISSION_DATASET="$dataset" python -m omission.rev_meta
done
```

## Ledger experiments

The [ledger client](../omission/chain.py) uses HI-Small and [OmissionOracle](../contracts/OmissionOracle.sol). Local networks require Docker. Set `PURECHAIN_PRIVATE_KEY` to a disposable test key in the environment or the repository's ignored `.env` file. The [account helper](../finverity/accounts.py) uses it even for local networks. Keep the key private and never commit `.env`.

Start a fresh four-validator [Besu network](../infra/besu.py) before submitting transactions. The two runs use 16 banks. With `--dropout`, the client simulates one missing bank in the last epoch.

```bash
python -m infra.besu up 4
python -m omission.chain --backend besu --mode publish --epochs 10 --dropout
python -m omission.chain --backend besu --mode commit --epochs 10 --dropout
```

Keep Besu running for the 100-bank comparison. A single client sends all transactions, so fewer epochs fit in the 30-block reveal window for publish and accumulate runs.

```bash
python -m omission.chain --backend besu --banks 100 --epochs 10 --mode commit --dropout
python -m omission.chain --backend besu --banks 100 --epochs 4 --mode publish --dropout
python -m omission.chain --backend besu --banks 100 --epochs 2 --mode accumulate --dropout
python -m infra.besu down
```

Move the newly generated `*_B100_*` files from [chain/](../results/paper2/chain/) to [chain_B100/](../results/paper2/chain_B100/) before reporting. The 16-bank table reads all runs directly under `chain/`.

For the remaining ledgers, use `python -m omission.chain --backend BACKEND --mode MODE --epochs N` with the settings below, once per mode. Stop each local network with the corresponding `down` command when finished.

| Backend | Start | Modes | Epochs | Extra flag |
| --- | --- | --- | ---: | --- |
| [`poa2_local`](../infra/poa2.py) | `python -m infra.poa2 up` | accumulate, publish, commit | 10 | `--dropout` |
| [`ethpos`](../infra/ethpos.py) | `python -m infra.ethpos up` | publish | 3 | `--dropout` |
| `purechain` | Live network | accumulate, publish | 3 | None |

For live PureChain, set `PURECHAIN_RPC` and `PURECHAIN_CHAIN_ID` alongside the test key. These commands submit public transactions. The client reads Clique and PureChain state eight blocks deep and waits for finality on the Ethereum devnet.

The separate [local PureChain launcher](../infra/purechain_local.py) expects `purechain-geth-v1.0.1-linux-amd64` and `autoMine-v2.js` from [PureChain v1.0.1](https://github.com/gieworld/purechain_testnet/releases/tag/v1.0.1) in `build/purechain/`. It checks the binary's SHA-256 before startup.

## Zero-knowledge proof

The [Python model](../omission/zk/run.py) reads HI-Small, the saved verifier measurements and the Poseidon constants from circomlibjs. Use Node.js and npm to install the constants under a tools directory outside the clone.

```bash
export TOOLS="$HOME/omission-tools"
npm install --prefix "$TOOLS" circomlibjs@0.1.7 circomlib@2.0.5 snarkjs@0.7.5
export POSEIDON_CONSTANTS="$TOOLS/node_modules/circomlibjs/src/poseidon_constants.json"
python -m omission.zk.run
```

To reproduce the [Groth16 timings](../omission/zk/prove.py), place Circom 2.2.2 at `$TOOLS/bin/circom` and set `PTAU` to the absolute path of a prepared powers-of-tau file. The study used a local single-contributor setup of size 2²⁰ for timing only. It carries no trust guarantee.

```bash
python -m omission.zk.prove --tools "$TOOLS" --ptau "$PTAU" --sizes 64 256
```

For [verifier gas measurements](../omission/zk/gas.py), use the local ledger prerequisites above and Solidity 0.8.19. Rerun the model afterwards to refresh the [proof tables and macros](../paper2/zk/).

```bash
python -m pip install py-ecc==8.0.0
python -c "import solcx; solcx.install_solc('0.8.19')"
python -m infra.poa2 up
python -m omission.zk.gas --backend poa2_local
python -m omission.zk.gas --backend poa2_local --real "$TOOLS/build/n64" "$TOOLS/build/n256"
python -m infra.poa2 down
python -m omission.zk.run
```

## AML case study

Use a separate Python 3.10 environment with HI-Small. The [study](../omission/x_aml.py) used PyTorch 2.5.1, CUDA 12.4 and IBM's [Multi-GNN](https://github.com/IBM-Labs/Multi-GNN) at commit [`252b025`](https://github.com/IBM-Labs/Multi-GNN/commit/252b0252afca109d1d216c411c59ff70753b25fc). Start in a new shell at the repository root.

```bash
python3.10 -m venv ../omission-ml
source ../omission-ml/bin/activate
git clone https://github.com/IBM-Labs/Multi-GNN.git ../Multi-GNN
git -C ../Multi-GNN checkout 252b025
export MULTIGNN="$PWD/../Multi-GNN"
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-ml.txt python-dotenv -f https://data.pyg.org/whl/torch-2.5.1+cu124.html
mkdir -p data/processed
```

This example trains one per-bank Multi-GIN model and evaluates insider deletions, effects on other transfers and hourly verification. The streaming command resumes from its existing output. For a fresh run, first move the included [streaming CSV](../results/paper2/aml/x10_stream_views_gin_standard_s0.csv) outside the clone.

```bash
args=(--setting views --model gin --variant standard --seed 0 --gpu 0)
python -m omission.x_aml train "${args[@]}" --epochs 50
python -m omission.x_aml attack "${args[@]}"
python -m omission.x_aml spill "${args[@]}"
python -m omission.x_aml stream "${args[@]}" --every 1
```

Use `--setting global` for the pooled monitor, `--model pna` for Multi-PNA or `--variant dropedge` and `--variant omission` for the alternative training methods.

Set `AML_WORKERS=0` to reduce memory use. Training saves a checkpoint each epoch and evaluation saves completed scenarios. The [GPU job launcher](../omission/lane.sh) and [queue](../omission/queue.sh) document the shared server setup.

## Tables and figures

Return to the Python 3.13 environment. [`omission.report`](../omission/report.py) uses the saved results to write [LaTeX tables and macros](../paper2/generated/) and [figures](../paper2/figures/). It skips the anomaly analysis if HI-Small is missing. The final command prints additional tables to the terminal.

```bash
source .venv/bin/activate
python -m omission.report
python -m omission.rev_tables
```

## Code and experiment index

| Experiment | Implementation |
|---|---|
| Coverage, detection, sizing and collusion (X1–X4) | [Transfer keys](../omission/data.py), [signed sketches](../omission/iblt.py), [aggregation](../omission/protocol.py) and [experiment runner](../omission/run.py) |
| Booking delays, scale and feed completeness (X5, X5b, X12, X13) | [Experiment runner](../omission/run.py) and [dataset metadata](../omission/rev_meta.py) |
| Smart contract and ledger measurements (X6) | [OmissionOracle](../contracts/OmissionOracle.sol), [ledger experiments](../omission/chain.py), [RPC client](../finverity/backends/evm.py) and [launchers](../infra/) |
| Computation cost (X7) | [Per-bank benchmarks](../omission/bench.py) |
| Graph monitoring and recovery (X8, X10, X11) | [Model and graph construction](../omission/aml.py) and [training and evaluation](../omission/x_aml.py) |
| Publication order and dropouts (X9) | [Scenarios](../omission/attacks.py) |
| Partitioned retries (X14) | [Sizing comparison](../omission/x14_partition.py) |
| Proof benchmarks | [Field sketch](../omission/zk/fsketch.py), [constraint model](../omission/zk/circuit.py), [Circom circuit](../omission/zk/circuits/sketch_binding.circom), [prover](../omission/zk/prove.py) and [verifier costs](../omission/zk/gas.py) |

The [first](../omission/rev_queue.sh) and [second](../omission/rev_queue2.sh) revision queues record how the extra experiments ran on the shared server. The [pipeline](../omission/pipeline.sh) and [memory watchdog](../omission/watchdog.sh) support long GPU jobs.

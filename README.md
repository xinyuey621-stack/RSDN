# RSDN

Implementation of RSDN for graph representation learning and link prediction.
The core pipeline learns dual-branch node embeddings with adaptive knowledge
transfer and gated fusion, then evaluates the embeddings for link prediction.

## Installation

Run the following commands from the repository root:

```bash
conda env create -f environment.yml
conda activate rsdn
```

Core training requires a CUDA-enabled GPU and a compatible PyTorch installation.

## Quick start

Check the graph and pretrained inputs, then run training and evaluation:

```bash
python run_rsdn.py --dataset a_thaliana --check-inputs
CUDA_VISIBLE_DEVICES=0 python run_rsdn.py --dataset a_thaliana
```

Results are saved under `outputs/rsdn/`. `per_trial.csv` contains individual
results, and `summary.csv` contains their means and standard deviations.
The `representation` value `fused` identifies the fused embeddings.

To view available options:

```bash
python run_rsdn.py --help
```

For the scalable implementation and its running instructions, see
[SCALABLE.md](SCALABLE.md).

## Acknowledgment

This project builds on [DNE](https://github.com/rui-yan/DNE).
See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
for licensing and attribution.

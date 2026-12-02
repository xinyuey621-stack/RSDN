# Packaging validation

Checks performed while assembling this source package on 2026-11-26:

| Check | Result |
| --- | --- |
| Original/released Atha and Cele graph node/edge order | Exact sequence match |
| 712 core and six helpers versus existing No1 semantic pins | Passed |
| Both data loaders and all four pretrained inputs | Passed shape/finiteness checks |
| Released source versus authoritative No1, controlled two-epoch CPU optimization | Passed |
| Unit checks in `tests/test_release.py` | 4 passed |
| JC, CN, PA, RA, Katz on both real example graphs | All completed, one trial each |
| DeepWalk and Node2Vec on both real example graphs | All completed at reduced walk/embedding budgets |
| Scalable synthetic CPU training, export, and downstream evaluation | Completed |
| Scalable frozen-artifact independent test | Matched recorded test score |

The controlled optimization check reused the existing No1 numerical parity test:
32 synthetic nodes, 256 dimensions, two actual optimizer epochs, and identical
controlled preprocessing/GAN outputs. It compared losses, gradients, parameter
updates, and all three exported representations. Preprocessing/GAN fixtures in
this check were controlled inputs, not a full real-data training run.

## Functional baseline commands

For each of `a_thaliana` and `c_elegans`, the following configurations completed:

```bash
python run_baselines.py --dataset a_thaliana \
  --methods JC CN PA RA Katz --trials 1 --output /tmp/rsdn-heuristics-check

python run_baselines.py --dataset a_thaliana \
  --methods DeepWalk Node2Vec --trials 1 --dim 16 \
  --walk-number 1 --walk-length 4 --w2v-epochs 1 \
  --output /tmp/rsdn-walks-check
```

Use a different/new output path for each command or data set. The walk settings
are intentionally reduced functional checks, not the default benchmark budget.

## Environments actually used

The 712 input/parity/unit checks and baseline runs used Python 3.9 with
Torch 1.13.1, NumPy 1.26.4, SciPy 1.13.1, NetworkX 3.2.1, Gensim 4.4.0,
Pandas 1.2.4, scikit-learn 1.6.1, and XGBoost 2.1.4.

The scalable CPU smoke and frozen retest used an existing environment without
PyG: Torch 2.0.0+cu118, NumPy 1.24.3, SciPy 1.10.1, OGB 1.3.6,
Pandas 2.0.3, and scikit-learn 1.3.2. Optional process-memory sampling was
unavailable there because psutil was not installed; this does not affect scores.

An initial scalable attempt in the original environment crashed while OGB
auto-imported an installed, incompatible `torch_scatter` extension through PyG.
The same source passed in the existing environment without that optional stack;
no model or evaluator was substituted. A clean installation following this
release's requirements does not request PyG, DGL, or torch_scatter. When reusing
an existing environment, keep any installed graph extensions compatible with
its Torch version.

## Limits of this validation

No CUDA device was available to the packaging process. Full 712 training on the
two real graphs, full five-trial default baseline runs, and real large-graph
benchmark training were not completed here. The exact clean-install recipe in
`requirements.txt` was not recreated during packaging. The historical 712
pretraining split and complete row-generation provenance remain unavailable.
No final paper metric is claimed or bundled as a result of these checks.

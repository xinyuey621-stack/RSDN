# Reproduction scope

The small-graph source is the workspace's audited No1 **712** implementation.
`code/no1_contract.py` retains the existing executable-AST hash for the model and
six helper modules. It works without access to the private/original sibling
checkout. The release does not introduce numerical fixes into that algorithm.
Its historical sampling, policy update, fixed optimizer constants, GAN training,
and dense PPMI computation are preserved.

## Data and pretrained inputs

| Data set | Nodes | Undirected edges | Layer 0/1 shape |
| --- | ---: | ---: | --- |
| A. thaliana | 2,774 | 6,205 | (2774, 256) each |
| C. elegans | 2,528 | 3,864 | (2528, 256) each |

Both CSV files have a `source,target` header and retain string protein IDs.
Graphs preserve file insertion order, duplicate-edge collapse, and any original
self-loops. The loader does not remove components or reorder nodes. During
packaging its node and edge sequences were compared to the original loader.

The four pretrained tables are copied unchanged from the No1 inputs used by the
audited entry. Their hashes appear in `SOURCE_MANIFEST.json`. Tensor shape and
finiteness are checked before training. **The original split used to train these
tables, and the complete record generating their row order, were not available.**
Matching shapes and preserving graph order do not establish that these inputs
were trained without held-out edges. This bundle supports running the historical
core with those supplied inputs; it does not establish a leakage-free,
from-scratch reconstruction of the original paper results. No newly invented
pretraining procedure is presented as the missing historical procedure.

## Historical small-graph evaluation

For each trial, seeds are `trial + 1`. An outer split removes 10% of graph edges
for testing. An inner split removes 10% of the remaining edges, then divides
that supervised sample into 70% training and 30% validation. Approximately 81%
of original positive edges remain visible to the encoder. Equal counts of
positive and sampled negative examples are requested at each holdout stage.

The existing splitter is retained for compatibility. It can generate repeated
negative pairs or self-pairs. Inner negatives are sampled against the reduced
outer graph, so global disjointness against outer held-out positives is not
guaranteed. These behaviors should be considered when interpreting any newly
generated result; this release does not silently relabel that protocol as a
new leakage-free benchmark.

RSDN and the walk baselines use XGBoost with 500 trees, learning rate 0.05, depth
5, subsample 0.8, column sampling 0.8, feature standardization, and the historical
class-weight calculation. Each representation selects one of four edge operators
by its rounded validation ROC-AUC, preserving the historical tie behavior.
The selected model is then evaluated on test data. 712 CSV metrics retain its
historical rounding; baseline ROC-AUC/AP are computed from unrounded scores.

The startup `--seed` does not control every random draw. The downstream entry
sets trial seeds 1..N, and 712 `prepare_data()` resets Torch and NumPy to zero.
GPU kernels, eigensolvers, Python hashing, dependency versions, and hardware may
also affect numerical results. Set `PYTHONHASHSEED=0` before launching Python
when comparing repeated executions on the same machine.

## Large-graph variant

The large-graph path is a separately named implementation with train-edge-only
structural preprocessing, its own masked pretraining, sampled relation losses,
candidate-based adversarial sampling, and an MLP decoder. It includes its own
pretraining stage. It cannot fill the missing historical 712 pretraining records
or validate 712's historical inputs. See `SCALABLE.md` for executable commands.

The upload package contains no precomputed final benchmark table. Packaging
checks, reduced-budget baseline runs, and synthetic checks are not evidence that
the paper's final numbers have been independently reproduced.

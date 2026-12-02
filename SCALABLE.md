# Large-graph RSDN variant

The package includes the existing `rsdn_scalable_v1` source without adding any
other data sets to the release. The module is kept under
`revision_rsdn/scalable_rsdn/` to preserve its imports and repository-root path
resolution.

## Install and check

From the repository root:

```bash
conda activate rsdn
python -m pip install -r requirements-scalable.txt
python -m revision_rsdn.scalable_rsdn.run --help
bash scripts/smoke_scalable.sh
```

The smoke script uses a temporary directory, a synthetic graph, CPU execution,
and a deliberately small training budget. It checks graph preparation, sharded
co-occurrence, masked subgraph pretraining, main training, embedding export,
downstream fitting, and a second test evaluation from frozen artifacts. It
does not download data or add generated files to the repository.

## Run on an external large graph

The existing loader supports official OGB link-prediction data. These commands
are optional examples requiring separately obtained data; **none of these data
sets is included in this package**. Downloads happen only when `--download` is
explicitly supplied. To use data already on disk, omit that option.

```bash
CUDA_VISIBLE_DEVICES=0 python -m revision_rsdn.scalable_rsdn.run \
  --dataset ogbl-collab --download --no-node-features \
  --output outputs/scalable/collab_seed1 --seed 1
```

The same loader accepts `ogbl-ppa`, `ogbl-citation2`, and `ogbl-ddi`. An alternative
storage location can be supplied with `--data-root PATH --cache-root PATH`.
No baseline method is added through this optional path.

The default complete configured budget is ten pretraining epochs, ten main
epochs, and twenty decoder epochs. No debug step cap is set by default. Debug
caps such as `--main-max-steps 1` are labeled as debug runs in result metadata.
These commands are runnable configurations, not claims of published performance
or measured completion on every supported data set.

To prepare structural caches without starting training:

```bash
python -m revision_rsdn.scalable_rsdn.run \
  --dataset ogbl-collab --prepare-only \
  --output outputs/scalable/collab_prepare
```

After training, independently evaluate the frozen decoder and embeddings:

```bash
python -m revision_rsdn.scalable_rsdn.test \
  --run-dir outputs/scalable/collab_seed1 --device cpu
```

Use a new output directory for each run. Defaults place derived graph caches
under `data/rsdn_scalable/` and external OGB files under `data/ogb/`; both are
ignored by Git.

## What changes relative to 712

| Stage | Scalable implementation |
| --- | --- |
| Structure | CSR adjacency; diffusion or sparse Laplacian position features |
| Pretraining | Bounded sampled subgraphs and a masked identity objective |
| Co-occurrence | Sharded on-disk counts and sparse PPMI lookup |
| Main training | Minibatches and online sampled walk contexts |
| Adversarial sampling | Fixed candidate pools and generator policy updates |
| Branches | Dual MLPs, pretrained residuals, LayerNorm, learned gate |
| Distillation | Sampled context relations and directional transfer |
| Downstream | Independent MLP and official OGB ranking evaluation |

The code avoids a global dense N×N matrix, but memory and disk use still depend
on graph size, fill-in, walk counts, co-occurrence density, and selected budgets.
Its official OGB metrics and its MLP decoder differ from the small-graph
ROC-AUC/XGBoost protocol. Report its model name and configuration separately.

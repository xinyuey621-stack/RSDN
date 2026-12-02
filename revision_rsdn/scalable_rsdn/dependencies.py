"""Fail before expensive work if official evaluation is unavailable."""
from importlib import metadata


def check_ogb():
    try:
        from ogb.linkproppred import Evaluator
        metadata.version('ogb')
        Evaluator(name='ogbl-collab')
    except (ImportError, metadata.PackageNotFoundError) as error:
        raise RuntimeError(
            'OGB is unavailable in this Python environment. Install the package '
            'or add its existing installation to PYTHONPATH before starting. '
            'Completed embeddings can be reused with scalable_rsdn.resume_downstream.'
        ) from error

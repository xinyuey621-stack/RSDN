"""Portable locations and validated historical tensor loading."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EMBEDDING_PATTERNS = {
    'a_thaliana': 'atha_gcn_layer{layer}_embeddings.pt',
    'c_elegans': 'c_elegans_gcn_layer{layer}_embeddings.pt',
}


def resolve_embedding_paths(args):
    explicit = (getattr(args, 'embedding_layer0', None),
                getattr(args, 'embedding_layer1', None))
    if any(explicit) and not all(explicit):
        raise ValueError('Specify both pretrained layer paths.')
    if all(explicit):
        paths = explicit
    else:
        base = Path(getattr(args, 'embedding_dir', ROOT / 'pretrained'))
        paths = [base / EMBEDDING_PATTERNS[args.dataset].format(layer=i) for i in (0, 1)]
    paths = tuple(Path(p).expanduser().resolve() for p in paths)
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    return paths


def load_pretrained_embeddings(args, num_nodes, feature_dim=256, device='cpu'):
    import torch

    result = []
    for path in resolve_embedding_paths(args):
        value = torch.load(path, map_location='cpu', weights_only=True)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != (num_nodes, feature_dim):
            raise ValueError(f'{path}: expected tensor shape {(num_nodes, feature_dim)}')
        if not value.is_floating_point() or not torch.isfinite(value).all():
            raise ValueError(f'{path}: expected finite floating point values')
        result.append(value.to(device))
    return tuple(result)


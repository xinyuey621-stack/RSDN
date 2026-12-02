"""Fail closed if the executable 712 algorithm drifts from the audited No1 source.

Only two interface changes are allowed: removing unused imports and replacing
two hardcoded Cora tensor paths with the validated, explicit input loader.
This checks source logic; it does not establish historical tensor provenance or
numerical determinism across machines. No model or tensor is imported here.
"""
import ast
import hashlib
import json
from pathlib import Path


REVISION_ROOT = Path(__file__).resolve().parent
MODEL_FILE = REVISION_ROOT / 'models/DNE_KL_RL_speed_coo_pretrain712.py'
DEFAULT_REFERENCE_ROOT = REVISION_ROOT / '_historical_reference_not_bundled'
REFERENCE_MODEL = 'code/models/DNE_KL_RL_speed_coo_pretrain712.py'
NO1_SHA256 = 'af9d499163eba79a20cf9301d664558d6cbe5fb4485531f839fa03b221288323'
NO1_LF_SHA256 = '1e607047dfe4a3071bb1146c8475ecf28de8169448b1147df379caf116334ceb'
# Computed once from the audited No1 source using the exact normalization below.
NO1_SEMANTIC_SHA256 = '8ae5b19058a20bab03636785e74d87fcbcccbb1e1903e3e24131feced1714396'
HELPER_SEMANTIC_SHA256 = {
    'models/node2vec.py': '8effd0059a7cf728cf6ee1328202f518f58c1b9c895420fba761558ffa408db2',
    'models/node2vec2.py': 'ea9f619198f2aa0cec82a612b20efb94d7989ada9eede8fc5bcbb401fcdbaa8a',
    'models/le.py': 'de192727df581662b6d71382f90c862f7656d909c9f862be11eb75b42a817463',
    'utils/walker.py': '78a18ffb9f091483640e6ae8f237910ce8433abc4e603beffcdc540cc8650db1',
    'utils/alias.py': '80a0b8430946984039acc985fc08a3c9e27927c4005047eb7eed885cacf6f95a',
    'utils/utils_graph.py': 'd92aa24f1c1a887704d4be7f0a8ac12b1cea8b46039ba43cd09445408a958608',
}

_DEAD_IMPORTS = {
    'models.KnowledgeDistiller_speed': {'KnowledgeDistiller'},
    'models.Local_Global': {'GlobalPOSFeatureExtractor', 'LocalPOSFeatureExtractor',
                            'GlobalFeatureExtractor', 'LocalFeatureExtractor'},
    'tasks.link_prediction_heuristic': {'jaccard_similarity'},
}


def _dump(node):
    # Python 3.12 added an empty type_params field to every function/class.
    # Serialize explicit fields so Python 3.9 (DNE) and newer audit environments
    # agree, without ignoring nonempty type parameters or any executable field.
    def stable(value):
        if isinstance(value, ast.AST):
            return {'node': type(value).__name__, 'fields': {
                key: stable(item) for key, item in ast.iter_fields(value)
                if not (key == 'type_params' and item == [])}}
        if isinstance(value, list):
            return [stable(item) for item in value]
        if value is Ellipsis:
            return {'constant': 'Ellipsis'}
        return value
    return json.dumps(stable(node), sort_keys=True, separators=(',', ':'))


def _sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _same_statement(node, text):
    return _dump(node) == _dump(ast.parse(text).body[0])


class _StripStrings(ast.NodeTransformer):
    def visit_Expr(self, node):
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return None
        return self.generic_visit(node)


def _remove_dead_imports(tree):
    kept = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module in _DEAD_IMPORTS:
            names = {alias.name for alias in node.names}
            if names != _DEAD_IMPORTS[node.module] or any(a.asname for a in node.names):
                raise RuntimeError('Unexpected symbols in an allowlisted unused import')
            # Do not hide a new use of a formerly dead import.
            if any(isinstance(n, ast.Name) and n.id in names for n in ast.walk(tree)):
                raise RuntimeError('An allowlisted unused import is now used')
            continue
        kept.append(node)
    tree.body = kept
    return tree


def _model_tree(source):
    tree = _remove_dead_imports(_StripStrings().visit(ast.parse(source)))
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == 'FreeKD_DNE_QL_speed']
    if len(classes) != 1:
        raise RuntimeError('Expected exactly one executable 712 class')
    constructors = [n for n in classes[0].body if isinstance(n, ast.FunctionDef)
                    and n.name == '__init__']
    if len(constructors) != 1:
        raise RuntimeError('Expected exactly one 712 constructor')
    constructor = constructors[0]
    old = [
        "self.retrain_x_pos1 = torch.load('/home/yxy/Project/mycode/No1myDNE-main-raw/code/retrain/cora_gcn_layer0_embeddings.pt').to(self.device)",
        "self.retrain_x_pos2 = torch.load('/home/yxy/Project/mycode/No1myDNE-main-raw/code/retrain/cora_gcn_layer1_embeddings.pt').to(self.device)",
    ]
    new = [
        'from paths import load_pretrained_embeddings',
        'self.retrain_x_pos1, self.retrain_x_pos2 = load_pretrained_embeddings(args, self.graph.number_of_nodes(), self.num_pos_features, self.device)',
    ]
    candidates = []
    for index in range(len(constructor.body) - 1):
        block = constructor.body[index:index + 2]
        if any(all(_same_statement(n, s) for n, s in zip(block, expected))
               for expected in (old, new)):
            candidates.append(index)
    if len(candidates) != 1:
        raise RuntimeError('Pretrained inputs differ from both allowed No1 input interfaces')
    index = candidates[0]
    canonical = ast.parse('self.retrain_x_pos1, self.retrain_x_pos2 = NO1_VALIDATED_INPUT_TABLES').body
    constructor.body[index:index + 2] = canonical
    return tree


def _model_digest(source):
    return _sha(_dump(_model_tree(source)))


def _helper_digest(source):
    tree = _StripStrings().visit(ast.parse(source))
    tree.body = [n for n in tree.body if not _same_statement(n, 'sys.path.append("..")')]
    return _sha(_dump(tree))


def _method_hashes(tree):
    return {
        parent.name + '.' + child.name: _sha(_dump(child))
        for parent in tree.body if isinstance(parent, ast.ClassDef)
        for child in parent.body if isinstance(child, ast.FunctionDef)
    }


def verify_no1_model(reference_root=None):
    """Return a JSON-serializable audit, raising RuntimeError on algorithm drift.

    ``reference_root`` is the No1 project directory. When the authoritative copy
    is unavailable the same checked-in digests remain mandatory; an absent copy
    is explicitly recorded and is never treated as an unchecked pass.
    """
    source = MODEL_FILE.read_text()
    tree = _model_tree(source)
    actual = _sha(_dump(tree))
    if actual != NO1_SEMANTIC_SHA256:
        raise RuntimeError('712 algorithm differs from pinned No1: expected %s, got %s. '
                           'Do not label or resume this run as No1.' %
                           (NO1_SEMANTIC_SHA256, actual))
    helper_hashes = {}
    for relative, expected in HELPER_SEMANTIC_SHA256.items():
        path = REVISION_ROOT / relative
        value = _helper_digest(path.read_text())
        if value != expected:
            raise RuntimeError('No1 dependency logic changed: ' + str(path))
        helper_hashes[relative] = value
    reference = Path(reference_root).expanduser().resolve() if reference_root is not None \
        else DEFAULT_REFERENCE_ROOT
    authoritative = reference / REFERENCE_MODEL
    reference_status = 'unavailable_using_pinned_digests'
    reference_sha = None
    if authoritative.exists():
        reference_sha = hashlib.sha256(authoritative.read_bytes()).hexdigest()
        if _sha(authoritative.read_text()) != NO1_LF_SHA256:
            raise RuntimeError('Authoritative No1 source changed after the audit: ' + str(authoritative))
        if _model_digest(authoritative.read_text()) != actual:
            raise RuntimeError('Executable model differs from authoritative No1')
        for relative, expected in HELPER_SEMANTIC_SHA256.items():
            path = reference / 'code' / relative
            if not path.is_file() or _helper_digest(path.read_text()) != expected:
                raise RuntimeError('Authoritative No1 helper changed or is missing: ' + str(path))
        reference_status = 'matched_authoritative_source_and_helpers'
    return {
        'status': 'verified', 'protocol': 'no1_712_algorithm_v1',
        'model_path': str(MODEL_FILE),
        'model_sha256': hashlib.sha256(MODEL_FILE.read_bytes()).hexdigest(),
        'model_semantic_sha256': actual,
        'reference_path': str(authoritative), 'reference_status': reference_status,
        'reference_sha256': reference_sha, 'pinned_no1_sha256': NO1_SHA256,
        'method_semantic_sha256': _method_hashes(tree),
        'helper_semantic_sha256': helper_hashes,
        'allowed_interface_changes': ['remove_unused_imports',
            'replace_hardcoded_Cora_tables_with_validated_explicit_pretrained_inputs'],
        'scope': 'algorithm_equivalence_not_historical_data_or_tensor_provenance',
    }


if __name__ == '__main__':
    import json
    print(json.dumps(verify_no1_model(), indent=2))

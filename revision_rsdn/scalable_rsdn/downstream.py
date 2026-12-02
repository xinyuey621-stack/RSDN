"""Independent decoder training and official OGB ranking of frozen embeddings.

Edge features are formed one batch at a time. Validation selects a decoder;
the official test split is evaluated once after selection. Citation2 is scored
by query chunks and reduced over individual reciprocal ranks, including ties.
"""
import hashlib
import json
from importlib import metadata
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import __version__
from .models import PairScorer


METRICS = {"ogbl-ddi": "hits@20", "ogbl-collab": "hits@50",
           "ogbl-ppa": "hits@100", "ogbl-citation2": "mrr"}
SCHEMA_VERSION = 1


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _versions():
    versions = {"scalable_rsdn": __version__}
    for package in ("torch", "numpy", "scipy", "ogb"):
        versions[package] = metadata.version(package)
    return versions


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False))


def _synthetic(graph):
    return bool(graph.audit.get("synthetic", False))


def _validate_embeddings(graph, embeddings, chunk_size=65536):
    _require(embeddings.ndim == 2 and embeddings.shape[0] == graph.num_nodes
             and embeddings.shape[1] > 0, "Embedding shape does not match graph")
    _require(np.issubdtype(embeddings.dtype, np.floating), "Embeddings must be floating point")
    digest = hashlib.sha256()
    for start in range(0, len(embeddings), chunk_size):
        block = np.ascontiguousarray(embeddings[start:start + chunk_size])
        _require(np.isfinite(block).all(), "Non-finite frozen embeddings")
        digest.update(memoryview(block).cast("B"))
    return digest.hexdigest()


def _node_ids(values, num_nodes, label):
    values = np.asarray(values)
    _require(np.issubdtype(values.dtype, np.integer), f"Noninteger IDs in {label}")
    _require(values.size > 0 and values.min() >= 0 and values.max() < num_nodes,
             f"Missing or out-of-range IDs in {label}")
    return values


def _edge_array(values, num_nodes, label):
    values = _node_ids(values, num_nodes, label)
    _require(values.ndim == 2 and values.shape[1] == 2, f"Expected [E,2] {label}")
    return values


def _node_tensor(embeddings, indices, device):
    # Fancy indexing copies just this batch from a CPU ndarray or memory map.
    return torch.as_tensor(np.asarray(embeddings[indices]), dtype=torch.float32, device=device)


@torch.no_grad()
def _predict_pairs(embeddings, decoder, sources, targets, device, batch_size):
    _require(sources.ndim == targets.ndim == 1 and len(sources) == len(targets),
             "Expected matching one-dimensional source and target arrays")
    scores = np.empty(len(sources), dtype=np.float32)
    for start in range(0, len(sources), batch_size):
        stop = min(start + batch_size, len(sources))
        source = _node_tensor(embeddings, sources[start:stop], device)
        target = _node_tensor(embeddings, targets[start:stop], device)
        logits = decoder(source, target)
        _require(logits.shape == (stop - start,), "Decoder must return one logit per edge")
        _require(torch.isfinite(logits).all().item(), "Non-finite decoder scores")
        scores[start:stop] = logits.float().cpu().numpy()
    return scores


def _protocol(graph):
    return {
        "evaluator": "ogb.linkproppred.Evaluator",
        "metric": METRICS[graph.name],
        "score": "raw_decoder_logit",
        "candidate_layout": ("per_query_official_negative_targets" if graph.name == "ogbl-citation2"
                             else "shared_official_negative_edge_pool"),
        "ties": ("official_average_optimistic_pessimistic_rank" if graph.name == "ogbl-citation2"
                 else "official_strictly_above_Kth_negative"),
        "candidate_subsampling": False,
        "graph_policy": graph.audit.get("graph_policy", "official_train_only"),
        "validation_edges_added": bool(graph.audit.get("validation_edges_added", False)),
        "test_edges_added": bool(graph.audit.get("test_edges_added", False)),
        "synthetic": _synthetic(graph),
    }


def evaluate_decoder(graph, embeddings, decoder, split, device,
                     batch_size=65536, query_batch_size=64, output=None):
    """Evaluate all official candidates; ``output`` is an optional artifact directory."""
    from ogb.linkproppred import Evaluator

    _require(graph.name in METRICS, "Unsupported OGB dataset")
    _require(split in ("valid", "test"), "Evaluation split must be valid or test")
    _require(batch_size > 0 and query_batch_size > 0, "Evaluation batch sizes must be positive")
    _require(embeddings.ndim == 2 and embeddings.shape[0] == graph.num_nodes,
             "Embedding rows do not match graph")
    metric = METRICS[graph.name]
    evaluator = Evaluator(name=graph.name)
    _require(evaluator.eval_metric == metric, "OGB metric mismatch")
    data = graph.splits[split]
    directory = None if output is None else Path(output)
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
    was_training = decoder.training
    decoder.eval()
    try:
        if metric != "mrr":
            positive = _edge_array(data["edge"], graph.num_nodes, f"{split}.edge")
            negative = _edge_array(data["edge_neg"], graph.num_nodes, f"{split}.edge_neg")
            pos = _predict_pairs(embeddings, decoder, positive[:, 0], positive[:, 1], device, batch_size)
            neg = _predict_pairs(embeddings, decoder, negative[:, 0], negative[:, 1], device, batch_size)
            value = float(evaluator.eval({"y_pred_pos": pos, "y_pred_neg": neg})[metric])
            report = {"metric": metric, "value": value, "num_positive": len(pos),
                      "num_negative": len(neg), "protocol": _protocol(graph)}
            if directory is not None:
                path = directory / f"{split}_scores.npz"
                np.savez(path, y_pred_pos=pos, y_pred_neg=neg)
                report["scores_file"] = path.name
        else:
            sources = _node_ids(data["source_node"], graph.num_nodes, f"{split}.source_node")
            targets = _node_ids(data["target_node"], graph.num_nodes, f"{split}.target_node")
            negatives = np.asarray(data["target_node_neg"])
            _require(sources.ndim == targets.ndim == 1 and sources.shape == targets.shape,
                     "Citation2 positive source/target shapes differ")
            _require(negatives.ndim == 2 and negatives.shape[0] == len(sources)
                     and negatives.shape[1] > 0, "Invalid query-wise negative layout")
            if not _synthetic(graph):
                _require(negatives.shape[1] == 1000, "Official Citation2 requires 1000 negatives per query")
            per_query = np.empty(len(sources), dtype=np.float64)
            for start in range(0, len(sources), query_batch_size):
                stop = min(start + query_batch_size, len(sources))
                local_neg = _node_ids(negatives[start:stop], graph.num_nodes,
                                      f"{split}.target_node_neg[{start}:{stop}]")
                pos = _predict_pairs(embeddings, decoder, sources[start:stop], targets[start:stop],
                                     device, batch_size)
                neg = _predict_pairs(embeddings, decoder,
                                     np.repeat(sources[start:stop], negatives.shape[1]),
                                     local_neg.reshape(-1), device, batch_size)
                neg = neg.reshape(stop - start, negatives.shape[1])
                # OGB 1.3.6's numpy MRR path calls sum(dim=...), so use its
                # official CPU-tensor path (also the standard reference path).
                reciprocal = evaluator.eval({"y_pred_pos": torch.from_numpy(pos),
                                             "y_pred_neg": torch.from_numpy(neg)})["mrr_list"]
                per_query[start:stop] = reciprocal.cpu().numpy()
            # Weight every query equally, including a shorter final query chunk.
            value = float(per_query.sum(dtype=np.float64) / len(per_query))
            report = {"metric": metric, "value": value, "num_positive": len(sources),
                      "num_negative": int(negatives.size),
                      "negatives_per_query": int(negatives.shape[1]),
                      "protocol": _protocol(graph)}
            if directory is not None:
                path = directory / f"{split}_mrr.npy"
                np.save(path, per_query)
                report["per_query_mrr_file"] = path.name
        _require(np.isfinite(report["value"]) and 0 <= report["value"] <= 1,
                 "Invalid official metric value")
        return report
    finally:
        decoder.train(was_training)


def fit_decoder(graph, embeddings, output, device, epochs=20, batch_size=8192,
                lr=.001, seed=1, eval_every=1, eval_batch_size=65536,
                max_steps=0, metric_query_batch=64):
    """Fit a separate decoder; ``max_steps`` caps batches per epoch for debugging."""
    from .data import sample_non_neighbors

    _require(graph.name in METRICS, "Unsupported OGB dataset")
    _require(epochs > 0 and batch_size > 0 and eval_every > 0 and eval_batch_size > 0
             and metric_query_batch > 0 and max_steps >= 0 and lr > 0,
             "Invalid downstream training budget or batch size")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    _require(not (output / "decoder.pt").exists(), "Refusing to overwrite an existing decoder.pt")
    embedding_digest = _validate_embeddings(graph, embeddings)
    train_edges = _edge_array(graph.train_edges, graph.num_nodes, "train_edges")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    if torch.device(device).type == "cuda":
        torch.cuda.manual_seed_all(seed)
    architecture = {"dim": int(embeddings.shape[1]), "directed": bool(graph.directed),
                    "hidden_dim": None, "dropout": .1}
    decoder = PairScorer(**architecture).to(device)
    optimizer = torch.optim.Adam(decoder.parameters(), lr=lr)
    checkpoint_metadata = {
        "schema_version": SCHEMA_VERSION, "versions": _versions(), "dataset": graph.name,
        "graph_fingerprint": graph.fingerprint, "synthetic": _synthetic(graph),
        "embedding_shape": list(embeddings.shape), "embedding_dtype": str(embeddings.dtype),
        "embedding_sha256": embedding_digest, "architecture": architecture,
        "seed": seed, "metric": METRICS[graph.name], "protocol": _protocol(graph),
        "selection": "highest_full_validation_metric_first_epoch_on_tie",
        "negative_sampling": "one_uniform_nonself_nontraining_target_per_positive_source",
        "training": {"epochs": epochs, "batch_size": batch_size, "lr": lr,
                     "eval_every": eval_every, "max_steps_per_epoch": max_steps},
    }
    history, best_value, best_epoch = [], -float("inf"), None
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        fit_started = time.perf_counter()
        order = rng.permutation(len(train_edges))
        total_loss, seen, steps = 0., 0, 0
        decoder.train()
        for start in range(0, len(order), batch_size):
            if max_steps and steps >= max_steps:
                break
            batch = train_edges[order[start:start + batch_size]]
            negative = sample_non_neighbors(graph.train_adj, batch[:, 0], 1, rng)[:, 0]
            source = _node_tensor(embeddings, batch[:, 0], device)
            positive_target = _node_tensor(embeddings, batch[:, 1], device)
            negative_target = _node_tensor(embeddings, negative, device)
            pos_logits, neg_logits = decoder(source, positive_target), decoder(source, negative_target)
            loss = .5 * (F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits))
                         + F.binary_cross_entropy_with_logits(neg_logits, torch.zeros_like(neg_logits)))
            _require(torch.isfinite(loss).item(), "Non-finite downstream training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            for parameter in decoder.parameters():
                if parameter.grad is not None:
                    _require(torch.isfinite(parameter.grad).all().item(), "Non-finite decoder gradients")
            optimizer.step()
            total_loss += loss.item() * len(batch)
            seen += len(batch)
            steps += 1
        record = {"epoch": epoch, "loss": total_loss / seen, "steps": steps,
                  "positive_examples": seen, "negative_examples": seen,
                  "official_training_positives": len(train_edges),
                  "full_training_epoch": seen == len(train_edges),
                  "fit_seconds": time.perf_counter() - fit_started, "valid_seconds": 0.}
        if epoch % eval_every == 0 or epoch == epochs:
            valid_started = time.perf_counter()
            valid = evaluate_decoder(graph, embeddings, decoder, "valid", device,
                                     eval_batch_size, metric_query_batch)
            record["valid_seconds"] = time.perf_counter() - valid_started
            record["valid"] = valid
            if valid["value"] > best_value:
                best_value, best_epoch = valid["value"], epoch
                state = {name: tensor.detach().cpu().clone() for name, tensor in decoder.state_dict().items()}
                torch.save({"metadata": dict(checkpoint_metadata, best_epoch=best_epoch,
                                             best_valid=best_value), "state_dict": state},
                           output / "decoder.pt")
        history.append(record)
        _write_json(output / "downstream_history.json", history)
        print(json.dumps({"stage": "downstream", **record}, allow_nan=False), flush=True)
    # The test split is accessed only after all validation-based selection ends.
    checkpoint = torch.load(output / "decoder.pt", map_location="cpu")
    decoder.load_state_dict(checkpoint["state_dict"])
    decoder.eval()
    test_started = time.perf_counter()
    test = evaluate_decoder(graph, embeddings, decoder, "test", device,
                            eval_batch_size, metric_query_batch, output=output)
    test_seconds = time.perf_counter() - test_started
    status = "synthetic_smoke" if _synthetic(graph) else ("debug_steps" if max_steps else "full_training_budget")
    result = {"dataset": graph.name, "metric": METRICS[graph.name], "valid": best_value,
              "test": test["value"], "best_decoder_epoch": best_epoch, "seed": seed,
              "status": status, "synthetic": _synthetic(graph), "debug": max_steps > 0,
              "model": "scalable_rsdn_fixed_embedding_mlp_decoder",
              "graph_fingerprint": graph.fingerprint, "protocol": _protocol(graph),
              "versions": _versions(), "decoder_metadata": checkpoint["metadata"],
              "downstream_epochs": epochs, "max_steps_per_epoch": max_steps,
              "actual_positive_examples": sum(item["positive_examples"] for item in history),
              "actual_negative_examples": sum(item["negative_examples"] for item in history),
              "all_downstream_epochs_complete": all(item["full_training_epoch"] for item in history),
              "test_evaluations_during_fit": 1, "test_evaluation": test,
              "test_seconds": test_seconds, "downstream_seconds": time.perf_counter() - started}
    _write_json(output / "result.json", result)
    return result


def test_saved(run_dir, graph, device="cpu", batch_size=65536, query_batch_size=64):
    """Re-predict with frozen saved artifacts. No fitting, selection or file writes."""
    run_dir = Path(run_dir)
    checkpoint = torch.load(run_dir / "decoder.pt", map_location="cpu")
    saved = checkpoint["metadata"]
    _require(saved["schema_version"] == SCHEMA_VERSION, "Unsupported decoder checkpoint schema")
    _require(saved["dataset"] == graph.name and saved["metric"] == METRICS[graph.name],
             "Saved dataset/metric does not match loaded graph")
    _require(saved["graph_fingerprint"] == graph.fingerprint, "Graph fingerprint mismatch")
    _require(saved["synthetic"] == _synthetic(graph), "Synthetic/benchmark graph mismatch")
    embeddings = np.load(run_dir / "embeddings.npy", mmap_mode="r", allow_pickle=False)
    _require(saved["embedding_shape"] == list(embeddings.shape)
             and saved["embedding_dtype"] == str(embeddings.dtype), "Saved embedding shape/dtype mismatch")
    digest = _validate_embeddings(graph, embeddings)
    _require(digest == saved["embedding_sha256"], "Frozen embedding SHA256 mismatch")
    architecture = saved["architecture"]
    _require(architecture["dim"] == embeddings.shape[1]
             and architecture["directed"] == bool(graph.directed), "Decoder architecture mismatch")
    decoder = PairScorer(**architecture).to(device)
    decoder.load_state_dict(checkpoint["state_dict"])
    decoder.eval()
    report = evaluate_decoder(graph, embeddings, decoder, "test", device,
                              batch_size=batch_size, query_batch_size=query_batch_size)
    report.update({"dataset": graph.name, "run_dir": str(run_dir.resolve()),
                   "mode": "frozen_decoder_recompute", "best_decoder_epoch": saved["best_epoch"],
                   "synthetic": saved["synthetic"],
                   "debug": saved["training"]["max_steps_per_epoch"] > 0,
                   "graph_fingerprint": graph.fingerprint, "versions": _versions()})
    if (run_dir / "result.json").is_file():
        previous = json.loads((run_dir / "result.json").read_text())
        _require(previous["dataset"] == graph.name and previous["metric"] == report["metric"],
                 "Result metadata does not match graph/metric")
        report["recorded_test"] = previous["test"]
        report["debug"] = bool(report["debug"] or previous.get("debug_training_caps", False))
        report["run_status"] = previous.get("status")
        report["matches_recorded_test"] = bool(np.isclose(report["value"], previous["test"], rtol=0, atol=1e-8))
    return report

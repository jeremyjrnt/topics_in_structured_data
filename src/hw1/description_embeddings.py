"""Export and load reproducible description-embedding data for HW1."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import Request, urlopen

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits


MODEL = "qwen3-embedding:8b-q8_0"
ENTITIES = ("commodity", "subcommodity")
OUTPUT_DIR = Path("manual_features_data") / "description_embeddings"


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _catalogs(processed_dir):
    catalogs = {}
    for entity in ENTITIES:
        key = f"{entity}_id"
        frame = pd.read_parquet(processed_dir / "db" / f"{entity}.parquet", columns=[key, "description"])
        frame = frame.sort_values(key, ignore_index=True)
        if frame[key].isna().any() or frame[key].duplicated().any():
            raise ValueError(f"{entity}: missing or duplicate IDs.")
        frame["description"] = frame["description"].str.strip()
        if frame["description"].isna().any() or frame["description"].eq("").any():
            raise ValueError(f"{entity}: descriptions must be present for all entities.")
        catalogs[entity] = frame
    return catalogs


def _training_scope(processed_dir, catalogs):
    train = pd.read_parquet(processed_dir / "tasks" / "commodity-sales" / "train.parquet",
                            columns=["commodity_id", "prediction_timestamp"])
    cutoff = train["prediction_timestamp"].max()
    commodities = train[["commodity_id"]].drop_duplicates()
    with duckdb.connect(":memory:", config={"threads": 4}) as connection:
        connection.register("training_commodities", commodities)
        db = processed_dir / "db"
        connection.read_parquet(str(db / "transaction.parquet")).create_view("sales")
        connection.read_parquet(str(db / "product.parquet")).create_view("products")
        subcommodities = connection.execute("""
            SELECT DISTINCT p.subcommodity_id
            FROM sales s JOIN products p USING (product_id)
            JOIN training_commodities c USING (commodity_id)
            WHERE s.timestamp < ? AND s.quantity > 0 AND p.subcommodity_id IS NOT NULL
        """, [cutoff]).fetchnumpy()["subcommodity_id"]
    known_ids = {"commodity": commodities["commodity_id"], "subcommodity": subcommodities}
    fit_ids = {
        entity: frame.loc[frame[f"{entity}_id"].isin(known_ids[entity]), f"{entity}_id"].tolist()
        for entity, frame in catalogs.items()
    }
    return cutoff, fit_ids


def _read_snapshot(path, ids, key, model):
    with path.open(encoding="utf-8") as stream:
        snapshot = json.load(stream)
    if snapshot["model"] != model:
        raise ValueError(f"{path.name} uses {snapshot['model']}, expected {model}.")
    rows = sorted(snapshot["items"], key=lambda row: row[key])
    if [row[key] for row in rows] != ids.tolist():
        raise ValueError(f"{path.name} IDs do not match the catalog.")
    vectors = np.asarray([row["embedding"] for row in rows], dtype=np.float32)
    if vectors.shape != (len(ids), snapshot["dim"]):
        raise ValueError(f"{path.name} has an invalid embedding shape.")
    return vectors


def _ollama_embeddings(texts, model, batch_size=32):
    batches = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        payload = json.dumps({"model": model, "input": batch, "truncate": False}).encode()
        request = Request("http://127.0.0.1:11434/api/embed", data=payload,
                          headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=300) as response:
                result = json.load(response)
        except URLError as error:
            raise RuntimeError(f"Start local Ollama and load {model} before exporting embeddings.") from error
        vectors = np.asarray(result["embeddings"], dtype=np.float32)
        if result["model"] != model or vectors.ndim != 2 or len(vectors) != len(batch):
            raise ValueError("Ollama returned the wrong model or an invalid embedding batch.")
        batches.append(vectors)
    return np.concatenate(batches)


def _normalized(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Description embeddings must be finite and have nonzero length.")
    return vectors / norms


def _vector_column(matrix):
    return pa.FixedSizeListArray.from_arrays(pa.array(matrix.ravel(), type=pa.float32()), matrix.shape[1])


def _write_vectors(path, columns):
    pq.write_table(pa.table(columns), path, compression="zstd")


def build_description_data(processed_dir, *, model=MODEL, source="json", pca_rank=96):
    """Write all normalized vectors, the shared PCA, and all projected vectors."""
    processed_dir = Path(processed_dir)
    if source not in ("json", "ollama"):
        raise ValueError("source must be json or ollama.")
    catalogs = _catalogs(processed_dir)
    cutoff, fit_ids = _training_scope(processed_dir, catalogs)
    embeddings = {}
    for entity, frame in catalogs.items():
        key = f"{entity}_id"
        if source == "json":
            path = processed_dir / "addings" / f"{entity}_embeddings.json"
            vectors = _read_snapshot(path, frame[key], key, model)
        else:
            vectors = _ollama_embeddings(frame["description"].tolist(), model)
        embeddings[entity] = _normalized(vectors)
    if len({matrix.shape[1] for matrix in embeddings.values()}) != 1:
        raise ValueError("Both catalogs must share the same embedding dimension.")

    stacked = np.vstack(list(embeddings.values()))
    fit_mask = np.concatenate([
        frame[f"{entity}_id"].isin(fit_ids[entity]) for entity, frame in catalogs.items()
    ])
    fit_vectors = stacked[fit_mask]
    if not 1 <= pca_rank <= min(len(fit_vectors) - 1, fit_vectors.shape[1]):
        raise ValueError("PCA rank exceeds the capacity of the training-visible vectors.")
    with threadpool_limits(limits=4):
        pca = PCA(n_components=pca_rank, svd_solver="randomized", random_state=0).fit(fit_vectors)
        projected = (stacked - pca.mean_) @ pca.components_.T

    output = processed_dir / OUTPUT_DIR
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "format_version": 1,
        "model": model,
        "source": source,
        "embedding_dimension": stacked.shape[1],
        "pca_rank": pca_rank,
        "pca_random_state": 0,
        "training_cutoff": cutoff.isoformat(),
        "training_entity_counts": {name: len(ids) for name, ids in fit_ids.items()},
        "training_ids_sha256": _digest(fit_ids),
        "catalog_sha256": _digest({name: frame.to_dict("records") for name, frame in catalogs.items()}),
    }
    with TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp)
        offset = 0
        pc_columns = [f"pc_{i:03d}" for i in range(1, pca_rank + 1)]
        for entity, frame in catalogs.items():
            key = f"{entity}_id"
            _write_vectors(staging / f"{entity}_embeddings.parquet",
                           {key: frame[key], "embedding": _vector_column(embeddings[entity])})
            coordinates = pd.DataFrame(projected[offset:offset + len(frame)], columns=pc_columns)
            coordinates.insert(0, key, frame[key])
            coordinates.to_parquet(staging / f"{entity}_pca.parquet", index=False, compression="zstd")
            offset += len(frame)
        _write_vectors(staging / "pca_components.parquet", {
            "component": np.arange(1, pca_rank + 1),
            "explained_variance_ratio": pca.explained_variance_ratio_,
            "loadings": _vector_column(pca.components_),
        })
        _write_vectors(staging / "pca_mean.parquet", {"mean": _vector_column(pca.mean_[None, :])})
        for path in sorted(staging.glob("*.parquet")):
            path.replace(output / path.name)
        manifest = staging / "metadata.json"
        manifest.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        manifest.replace(output / manifest.name)
    return output


def load_description_data(processed_dir, n_components):
    """Read the explicit PCA exports and verify their catalog and training scope."""
    processed_dir = Path(processed_dir)
    output = processed_dir / OUTPUT_DIR
    manifest = output / "metadata.json"
    if not manifest.is_file():
        raise FileNotFoundError("Run src/hw1/description_embeddings.py to export the description data.")
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    if meta["format_version"] != 1 or not 1 <= n_components <= meta["pca_rank"]:
        raise ValueError("Unsupported export or PCA rank. Rebuild the description data.")
    catalogs = _catalogs(processed_dir)
    cutoff, fit_ids = _training_scope(processed_dir, catalogs)
    if (meta["catalog_sha256"] != _digest({name: f.to_dict("records") for name, f in catalogs.items()})
            or meta["training_cutoff"] != cutoff.isoformat()
            or meta["training_ids_sha256"] != _digest(fit_ids)):
        raise ValueError("Catalog descriptions or training visibility changed. Rebuild the description data.")
    coordinates = {}
    pc_columns = [f"pc_{i:03d}" for i in range(1, n_components + 1)]
    for entity, frame in catalogs.items():
        key = f"{entity}_id"
        values = pd.read_parquet(output / f"{entity}_pca.parquet", columns=[key, *pc_columns])
        if not values[key].equals(frame[key]):
            raise ValueError(f"The exported {entity} IDs do not match the catalog.")
        coordinates[entity] = values
    components = pd.read_parquet(output / "pca_components.parquet",
                                 columns=["component", "explained_variance_ratio"])
    if components["component"].tolist() != list(range(1, meta["pca_rank"] + 1)):
        raise ValueError("Invalid PCA component export.")
    return coordinates, components, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed_data"))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--source", choices=("json", "ollama"), default="json")
    parser.add_argument("--pca-rank", type=int, default=96)
    args = parser.parse_args()
    print(build_description_data(args.processed_dir, model=args.model, source=args.source, pca_rank=args.pca_rank))


if __name__ == "__main__":
    main()

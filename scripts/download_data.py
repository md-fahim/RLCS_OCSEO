"""Download the OLMo-3 DA-OCSEO train/eval parquet files, with solution text stripped.

The training parquet's `extra_info.solution` holds reasoning traces written by a third-party
reasoning model. They are never written to disk: each file is fetched from the HF hub into
memory (no `hf_hub_download`, so nothing lands in the HF cache), every `extra_info.solution`
is replaced by "", and only the stripped table is written. OCSEO uses the policy's own
verified-correct rollouts as success context, so it does not need those traces.

The launcher (`scripts/_run_verl.sh`) expects `data/verl/<DATASET>/<split>.parquet`.

Example:
    python scripts/download_data.py                     # both datasets into data/verl
    python scripts/download_data.py --dst ~/work/ocseo/data/verl
    python scripts/download_data.py --dataset amc23+aime24+aime25 --split val
"""
from __future__ import annotations

import argparse
import io
import os
import sys
from pathlib import Path

DEFAULT_REPO = "Leyiii/RLCSD"
DEFAULT_LOCAL_ROOT = Path("data/verl")

# (dataset_name, split). dataset_name matches `train_dataset` / `val_dataset` in configs.
DATASETS = [
    ("deepmath_filtered_level7_10", "train"),  # DeepMath difficulty 7-10 (problems + answers)
    ("amc23+aime24+aime25", "val"),            # math eval
]


# Any string longer than this outside the prompt / problem text is treated as possible trace text.
MAX_OTHER_TEXT = 1000
_PROBLEM_PATHS = {("prompt",), ("extra_info", "problem")}


def _check_no_trace_text(table) -> None:
    """Raise if any string outside the prompt / problem looks like reasoning text (fail closed)."""

    def walk(value, path):
        if isinstance(value, str):
            if tuple(p for p in path if not isinstance(p, int))[:2] in _PROBLEM_PATHS or path[:1] == ("prompt",):
                return
            if "<think>" in value or len(value) > MAX_OTHER_TEXT:
                raise ValueError(f"possible reasoning-trace text in field {'.'.join(map(str, path))!r}; refusing "
                                 "to write it (extend strip_solutions if this field must be kept)")
        elif isinstance(value, dict):
            for k, v in value.items():
                walk(v, path + (k,))
        elif isinstance(value, (list, tuple)):
            for v in value:
                walk(v, path)

    for name in table.column_names:
        for v in table.column(name).to_pylist():
            walk(v, (name,))


def strip_solutions(table):
    """Return `table` with every `extra_info.solution` set to "" (schema and other fields unchanged).

    Fails closed: raises ValueError if, after stripping, any string outside the prompt and
    `extra_info.problem` contains `<think>` or is longer than MAX_OTHER_TEXT characters.
    """
    import pyarrow as pa

    col = table.column("extra_info").combine_chunks() if "extra_info" in table.column_names else None
    if col is None or not pa.types.is_struct(col.type) or col.type.get_field_index("solution") < 0:
        _check_no_trace_text(table)
        return table
    fields = [col.type.field(i) for i in range(col.type.num_fields)]
    children = []
    for f in fields:
        child = col.field(f.name)
        if f.name == "solution":
            child = pa.array([""] * len(col), type=f.type)
        children.append(child)
    stripped = pa.StructArray.from_arrays(children, fields=fields, mask=col.is_null())
    out = table.set_column(table.column_names.index("extra_info"), table.field("extra_info"), stripped)
    _check_no_trace_text(out)
    return out


def fetch(repo_id: str, dataset: str, split: str, dst_root: Path, get=None) -> Path:
    """Fetch `<dataset>/<split>.parquet` into memory, strip solutions, write it under `dst_root`."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_url

    if get is None:
        import requests

        get = requests.get
    url = hf_hub_url(repo_id, f"{dataset}/{split}.parquet", repo_type="dataset")
    token = os.environ.get("HF_TOKEN")
    resp = get(url, headers={"Authorization": f"Bearer {token}"} if token else {}, timeout=600)
    resp.raise_for_status()
    table = strip_solutions(pq.read_table(io.BytesIO(resp.content)))
    out = Path(dst_root) / dataset / f"{split}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp)
    tmp.replace(out)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default=DEFAULT_REPO, help="HF dataset repo to pull from")
    p.add_argument("--dst", default=str(DEFAULT_LOCAL_ROOT), help="Local data root (default data/verl)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--all", action="store_true", help="Download every dataset (default)")
    g.add_argument("--dataset", choices=[d for d, _ in DATASETS], help="Single dataset name")
    p.add_argument("--split", choices=("train", "val"), help="Split to download (with --dataset)")
    a = p.parse_args(argv)

    if a.dataset:
        splits = [s for d, s in DATASETS if d == a.dataset]
        targets = [(a.dataset, a.split or splits[0])]
    else:
        targets = DATASETS
    for name, split in targets:
        path = fetch(a.repo, name, split, Path(a.dst).expanduser())
        print(f"wrote {path} (solutions stripped)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

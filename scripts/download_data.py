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


def strip_solutions(table):
    """Return `table` with every `extra_info.solution` set to "" (schema and other fields unchanged)."""
    import pyarrow as pa

    if "extra_info" not in table.column_names:
        return table
    col = table.column("extra_info").combine_chunks()
    if not pa.types.is_struct(col.type) or col.type.get_field_index("solution") < 0:
        return table
    fields = [col.type.field(i) for i in range(col.type.num_fields)]
    children = []
    for f in fields:
        child = col.field(f.name)
        if f.name == "solution":
            child = pa.array([""] * len(col), type=f.type)
        children.append(child)
    stripped = pa.StructArray.from_arrays(children, fields=fields, mask=col.is_null())
    return table.set_column(table.column_names.index("extra_info"), table.field("extra_info"), stripped)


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

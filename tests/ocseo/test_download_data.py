"""Data download streams the hub parquet into memory and strips solution text before writing."""

import importlib.util
import io
import pathlib

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("download_data", ROOT / "scripts" / "download_data.py")
dd = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(dd)


def _table():  # 2 rows shaped like the real parquet
    return pa.table({"prompt": [[{"role": "user", "content": "Q1"}], [{"role": "user", "content": "Q2"}]],
                     "reward_model": [{"ground_truth": "3", "style": "rule"}, {"ground_truth": "5", "style": "rule"}],
                     "data_source": ["deepmath", "deepmath"],
                     "extra_info": [{"index": 0, "problem": "Q1", "solution": "<think>TRACE-SENTINEL-1</think>"},
                                    {"index": 1, "problem": "Q2", "solution": "TRACE-SENTINEL-2"}]})


def test_strip_solutions_empties_only_solution():
    t = _table()
    out = dd.strip_solutions(t)
    assert out.schema == t.schema
    rows = out.to_pylist()
    assert [r["extra_info"]["solution"] for r in rows] == ["", ""]
    assert [r["extra_info"]["problem"] for r in rows] == ["Q1", "Q2"]
    assert [r["extra_info"]["index"] for r in rows] == [0, 1]
    assert [r["reward_model"]["ground_truth"] for r in rows] == ["3", "5"]
    assert out.column("prompt").to_pylist() == t.column("prompt").to_pylist()


def test_strip_solutions_without_solution_field_is_identity():
    t = pa.table({"extra_info": [{"index": 0, "problem": "Q"}], "data_source": ["amc23"]})
    assert dd.strip_solutions(t).equals(t)


def test_reasoning_text_in_another_field_refuses():
    """Review: stripping must fail loudly, not pass through, when trace text sits outside extra_info.solution."""
    t = pa.table({"prompt": [[{"role": "user", "content": "Q1"}]],
                  "extra_info": [{"index": 0, "problem": "Q1", "answer_trace": "<think>long trace</think>"}]})
    with pytest.raises(ValueError, match="answer_trace"):
        dd.strip_solutions(t)


def test_long_text_in_another_column_refuses():
    t = pa.table({"extra_info": [{"index": 0, "problem": "Q", "solution": "x"}], "notes": ["y" * 5000]})
    with pytest.raises(ValueError, match="notes"):
        dd.strip_solutions(t)


def test_fetch_strips_without_caching(tmp_path, monkeypatch):
    buf = io.BytesIO()
    pq.write_table(_table(), buf)

    class R:
        content = buf.getvalue()

        def raise_for_status(self):
            pass

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: pytest.fail("must not cache"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    seen = {}

    def get(url, **kw):
        seen["url"] = url
        return R()

    p = dd.fetch("Leyiii/RLCSD", "deepmath_filtered_level7_10", "train", tmp_path / "verl", get=get)
    assert p == tmp_path / "verl/deepmath_filtered_level7_10/train.parquet"
    assert "deepmath_filtered_level7_10/train.parquet" in seen["url"]
    assert b"TRACE-SENTINEL" not in p.read_bytes()
    assert [r["extra_info"]["solution"] for r in pq.read_table(p).to_pylist()] == ["", ""]
    assert sorted(x.name for x in (tmp_path / "verl").rglob("*") if x.is_file()) == ["train.parquet"]
    assert not (tmp_path / "hf").exists()


def test_only_olmo3_datasets_offered():
    assert dd.DATASETS == [("deepmath_filtered_level7_10", "train"), ("amc23+aime24+aime25", "val")]

"""Slurm scripts: chain decisions (lib.sh), sbatch headers, no secrets in scripts."""

import pathlib
import re
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPTS = ("lib.sh", "ocseo_olmo3_h200.sbatch", "ocseo_olmo3_smoke.sbatch", "setup_env.sbatch", "submit.sh")


def _bash(cmd):
    r = subprocess.run(["bash", "-c", cmd], cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return r.stdout


def _decide(run, total, prev, stalls, idx, maxc=12):
    out = _bash(f"source slurm/lib.sh; chain_decision {run} {total} {prev} {stalls} {idx} {maxc}")
    d, s = out.split()
    return d, int(s.split("=")[1])


def _ckpt(run, step):
    run.mkdir(exist_ok=True)
    (run / "latest_checkpointed_iteration.txt").write_text(str(step))


def _sbatch_directives(rel):
    out = {}
    for m in re.finditer(r"^#SBATCH\s+--([\w-]+)(?:=(\S+))?", (ROOT / rel).read_text(), re.M):
        out[m.group(1)] = m.group(2)
    return out


def test_first_job_runs(tmp_path):
    assert _decide(tmp_path / "r", 500, -1, 0, 0) == ("run", 0)


def test_finished_run_stops(tmp_path):
    _ckpt(tmp_path / "r", 500)
    assert _decide(tmp_path / "r", 500, 400, 0, 5)[0] == "finished"


def test_progress_resets_stalls(tmp_path):
    _ckpt(tmp_path / "r", 200)
    assert _decide(tmp_path / "r", 500, 100, 1, 3) == ("run", 0)


def test_one_stall_still_runs(tmp_path):
    _ckpt(tmp_path / "r", 100)
    assert _decide(tmp_path / "r", 500, 100, 0, 3) == ("run", 1)


def test_chain_stops_after_two_stalled_jobs(tmp_path):
    _ckpt(tmp_path / "r", 100)
    assert _decide(tmp_path / "r", 500, 100, 1, 4) == ("stalled", 2)


def test_chain_limit(tmp_path):
    _ckpt(tmp_path / "r", 300)
    assert _decide(tmp_path / "r", 500, 200, 0, 12)[0] == "chain_limit"


def test_ckpt_step_missing_is_zero(tmp_path):
    assert _bash(f"source slurm/lib.sh; ckpt_step {tmp_path}").strip() == "0"


def test_sourcing_lib_has_no_side_effects(tmp_path):
    assert _bash("source slurm/lib.sh; echo ok").strip() == "ok"


def test_sbatch_headers():
    h = _sbatch_directives("slurm/ocseo_olmo3_h200.sbatch")
    want = {"partition": "h200", "nodes": "2", "ntasks-per-node": "1", "gres": "gpu:2",
            "cpus-per-task": "32", "mem": "300G", "time": "2-00:00:00", "account": "xdu"}
    assert {k: h.get(k) for k in want} == want
    s = _sbatch_directives("slurm/ocseo_olmo3_smoke.sbatch")
    assert (s["nodes"], s["gres"], s["partition"], s["mem"]) == ("1", "gpu:2", "h200", "300G")
    e = _sbatch_directives("slurm/setup_env.sbatch")
    assert (e["partition"], e["gres"]) == ("h200", "gpu:1") and "mem" in e


@pytest.mark.parametrize("name", SCRIPTS)
def test_scripts_parse_and_keep_secrets_out(name):
    assert subprocess.run(["bash", "-n", f"slurm/{name}"], cwd=ROOT).returncode == 0, name
    text = (ROOT / "slurm" / name).read_text()
    assert "WANDB_API_KEY=" not in text and not re.search(r"wandb_v1_|[0-9a-f]{40}", text), name


def test_sbatch_uses_full_config_and_chains():
    t = (ROOT / "slurm/ocseo_olmo3_h200.sbatch").read_text()
    assert "configs/math_deepmath_ocseo_olmo3/olmo3_7b_think_${ARM}.yaml" in t
    assert "chain_decision" in t and "--dependency=afterany:$SLURM_JOB_ID" in t and "scancel" in t
    assert "prune_checkpoints.py" in t and "--run-dir" in t and "EXTRA_ARGS" in t


def test_submit_rejects_unknown_arm():
    r = subprocess.run(["bash", "slurm/submit.sh", "kl"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0 and "grpo|da_masked" in (r.stdout + r.stderr)

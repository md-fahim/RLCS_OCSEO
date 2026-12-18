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
    want = {"partition": "h200", "nodes": "4", "ntasks-per-node": "1", "gres": "gpu:2",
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
    assert "finish_run" in t and "EXTRA_ARGS" in t
    lib = (ROOT / "slurm/lib.sh").read_text()
    assert "prune_checkpoints.py" in lib and "--run-dir" in lib


def test_submit_rejects_unknown_arm():
    r = subprocess.run(["bash", "slurm/submit.sh", "kl"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0 and "grpo|da_masked" in (r.stdout + r.stderr)


def _fake_run(tmp_path, steps=(100, 200, 300)):
    run = tmp_path / "run"
    for s in steps:
        (run / f"global_step_{s}" / "actor").mkdir(parents=True)
    (run / "latest_checkpointed_iteration.txt").write_text(str(max(steps)))
    (run / "train_log.txt").write_text("step:1 - x:1\n")
    (run / "metrics.jsonl").write_text("{}\n")
    return run


def test_finish_run_copies_best_only_and_is_idempotent(tmp_path):
    run, dest = _fake_run(tmp_path), tmp_path / "results"
    (run / "pruned_checkpoints.json").write_text('{"best_step": 200, "kept_steps": [200, 300]}')
    cmd = f"source slurm/lib.sh; OCSEO_PRUNE=true finish_run {run} grpo {dest}"
    _bash(cmd)
    out = dest / "grpo" / "run"
    assert sorted(p.name for p in out.glob("global_step_*")) == ["global_step_200"]
    assert (out / "metrics.jsonl").exists() and (out / "train_log.txt").exists()
    assert (run / "train_log.txt").read_text().count("=== grpo exit 0 ===") == 1
    _bash(cmd)  # second call (e.g. the successor that sees "finished") changes nothing
    assert (run / "train_log.txt").read_text().count("=== grpo exit 0 ===") == 1


def test_finish_run_without_prune_record_copies_latest_only(tmp_path):
    run, dest = _fake_run(tmp_path), tmp_path / "results"
    _bash(f"source slurm/lib.sh; OCSEO_PRUNE=false finish_run {run} da_masked {dest}")
    assert sorted(p.name for p in (dest / "da_masked" / "run").glob("global_step_*")) == ["global_step_300"]


def test_peak_mib_is_numeric(tmp_path):
    csv = tmp_path / "gpu.csv"
    csv.write_text("timestamp, index, memory.used [MiB], memory.total [MiB]\n"
                   "t, 0, 120000 MiB, 143771 MiB\nt, 1, 95000 MiB, 143771 MiB\n")
    assert _bash(f"source slurm/lib.sh; peak_mib {csv}").strip() == "120000"


def test_wandb_unreachable_goes_offline():
    out = _bash("source slurm/lib.sh; OCSEO_WANDB_URL=http://127.0.0.1:9 wandb_check; echo mode=$WANDB_MODE")
    assert "mode=offline" in out


def test_ray_tmpdir_is_per_job_not_inherited():
    out = _bash("source slurm/lib.sh; RAY_TMPDIR=/tmp/ray_old SLURM_JOB_ID=42 ray_tmpdir")
    assert out.strip() == "/tmp/ray_42"


def test_ray_port_is_per_job():
    a = _bash("source slurm/lib.sh; SLURM_JOB_ID=587258 ray_port").strip()
    b = _bash("source slurm/lib.sh; SLURM_JOB_ID=587259 ray_port").strip()
    assert a != b and 20000 <= int(a) < 30000


def test_sbatch_finishes_from_both_paths():
    t = (ROOT / "slurm/ocseo_olmo3_h200.sbatch").read_text()
    assert t.count("finish_run") >= 2  # after training and when a successor finds the run finished


def test_job_env_puts_python_headers_on_cpath(tmp_path):
    # Triton (vLLM's compiler) builds a C helper that needs Python.h; Juno nodes have no python3.11-devel.
    inc = tmp_path / "py" / "include" / "python3.11"
    inc.mkdir(parents=True)
    (inc / "Python.h").touch()
    venv = tmp_path / "venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "activate").write_text("")
    out = _bash(f"module() {{ :; }}; export OCSEO_VENV={venv.parent} OCSEO_PY_INCLUDE={inc} CPATH=/x; "
                "source slurm/lib.sh; job_env; echo $CPATH")
    assert out.strip() == f"{inc}:/x"


def test_job_env_fails_without_python_headers(tmp_path):
    venv = tmp_path / "venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "activate").write_text("")
    r = subprocess.run(["bash", "-c", f"module() {{ :; }}; export OCSEO_VENV={venv.parent} "
                        f"OCSEO_PY_INCLUDE={tmp_path / 'missing'}; source slurm/lib.sh; job_env"],
                       cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert r.returncode != 0 and "Python.h" in r.stderr


def test_job_env_disables_nccl_p2p(tmp_path):
    # NCCL's P2P/CUMEM path between the two socket-separated H200s deadlocked the FSDP2 weight broadcast.
    inc = tmp_path / "inc"
    inc.mkdir()
    (inc / "Python.h").touch()
    venv = tmp_path / "venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "activate").write_text("")
    out = _bash(f"module() {{ :; }}; unset NCCL_P2P_DISABLE; export OCSEO_VENV={venv.parent} OCSEO_PY_INCLUDE={inc}; "
                "source slurm/lib.sh; job_env; echo $NCCL_P2P_DISABLE")
    assert out.strip() == "1"

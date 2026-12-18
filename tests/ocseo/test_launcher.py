"""Launcher (`scripts/_run_verl.sh`) in DRY_RUN mode: multi-node batch math, W&B ids, no secret leaks."""

import os
import pathlib
import re
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
FULL = ROOT / "configs/math_deepmath_ocseo_olmo3/olmo3_7b_think_da_masked.yaml"
SMOKE = ROOT / "configs/math_deepmath_ocseo_olmo3_smoke/olmo3_7b_think_da_masked.yaml"
KEY = "sk-SENTINEL-123"


def _dry(tmp_path, *args, cfg=FULL, env=None):
    data = tmp_path / "data" / "verl"
    for rel in ("deepmath_filtered_level7_10/train.parquet", "amc23+aime24+aime25/val.parquet"):
        (data / rel).parent.mkdir(parents=True, exist_ok=True)
        (data / rel).touch()
    copy = tmp_path / cfg.name
    shutil.copy(cfg, copy)
    e = {k: v for k, v in os.environ.items() if not k.startswith(("WANDB_", "RAY_"))}
    e.update({"DRY_RUN": "1", "WANDB_API_KEY": KEY, "OCSEO_ENV_FILE": str(tmp_path / "no.env"),
              "PATH": f"{pathlib.Path(sys.executable).parent}:{e['PATH']}"})
    e.update(env or {})
    if e.get("WANDB_API_KEY") is None:
        e.pop("WANDB_API_KEY")
    r = subprocess.run(["bash", str(ROOT / "scripts/_run_verl.sh"), str(copy), f"data_dir={tmp_path / 'data'}", *args],
                       cwd=ROOT, env=e, capture_output=True, text=True, timeout=120)
    return r.returncode, r.stdout + r.stderr


def _cmd(out):
    return next(line for line in out.splitlines() if line.startswith("DRY_RUN: python3 -m"))


def test_dry_run_multi_node_batch(tmp_path):
    rc, out = _dry(tmp_path, f"run_dir={tmp_path / 'run'}")
    assert rc == 0, out
    cmd = _cmd(out)
    for frag in ("trainer.nnodes=2", "trainer.n_gpus_per_node=2", "data.train_batch_size=64",
                 "actor_rollout_ref.actor.ppo_mini_batch_size=16", "trainer.total_training_steps=500",
                 "trainer.save_freq=100", "trainer.test_freq=50",
                 "actor_rollout_ref.model.path=allenai/Olmo-3-7B-Think", "privileged_text_source=self_rollout"):
        assert frag in cmd, frag
    assert '"wandb"' in cmd and "swan" + "lab" not in cmd.lower()
    assert not (tmp_path / "run").exists()  # dry run writes nothing


def test_dry_run_never_prints_wandb_key(tmp_path):
    rc, out = _dry(tmp_path, f"run_dir={tmp_path / 'run'}")
    assert rc == 0, out
    assert KEY not in out


def test_dry_run_reads_key_from_dotenv_without_printing(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("# secrets\nWANDB_API_KEY=sk-DOTENV-9\n")
    rc, out = _dry(tmp_path, f"run_dir={tmp_path / 'run'}",
                   env={"WANDB_API_KEY": None, "OCSEO_ENV_FILE": str(env_file)})
    assert rc == 0, out
    assert "sk-DOTENV-9" not in out
    assert "WANDB_API_KEY set" in out


def test_missing_key_falls_back_to_offline(tmp_path):
    rc, out = _dry(tmp_path, f"run_dir={tmp_path / 'run'}", env={"WANDB_API_KEY": None})
    assert rc == 0, out
    assert "WANDB_MODE=offline" in out


def test_dry_run_resume_reuses_wandb_id(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "latest_checkpointed_iteration.txt").write_text("100")
    (run / "wandb_run_id.txt").write_text("abc12345\n")
    rc, out = _dry(tmp_path, f"resume_dir={run}")
    assert rc == 0, out
    assert "DRY_RUN_ENV: WANDB_RUN_ID=abc12345 WANDB_RESUME=must" in out
    assert "trainer.resume_mode=auto" in _cmd(out)


def test_dry_run_resume_without_wandb_id_fails(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "latest_checkpointed_iteration.txt").write_text("100")
    rc, out = _dry(tmp_path, f"resume_dir={run}")
    assert rc != 0 and "wandb_run_id.txt" in out


def test_fresh_run_gets_new_wandb_id(tmp_path):
    rc, out = _dry(tmp_path, f"run_dir={tmp_path / 'run'}")
    assert rc == 0, out
    assert re.search(r"DRY_RUN_ENV: WANDB_RUN_ID=[0-9a-f]{8} WANDB_RESUME=allow", out), out


def test_run_dir_refuses_existing_checkpoint(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "latest_checkpointed_iteration.txt").write_text("100")
    rc, out = _dry(tmp_path, f"run_dir={run}")
    assert rc != 0 and "resume_dir" in out


def test_smoke_config_is_single_node(tmp_path):
    rc, out = _dry(tmp_path, f"run_dir={tmp_path / 'run'}", cfg=SMOKE)
    assert rc == 0, out
    cmd = _cmd(out)
    for frag in ("trainer.nnodes=1", "data.train_batch_size=32", "trainer.total_training_steps=4"):
        assert frag in cmd, frag
    assert '"wandb"' not in cmd


def test_main_ppo_redacts_wandb_key():
    src = (ROOT / "third_party/verl/verl/trainer/main_ppo.py").read_text()
    for name in ("WANDB_API_KEY", "WANDB_RUN_ID", "WANDB_RESUME", "WANDB_MODE", "WANDB_DIR", "HF_HOME",
                 "HF_HUB_OFFLINE"):
        assert f'"{name}"' in src, name
    assert 'printable_env["WANDB_API_KEY"] = "<redacted>"' in src
    assert "SWAN" + "LAB" not in src


def test_main_ppo_forwards_launcher_env_to_ray_workers():
    """Review: on an external Ray cluster workers only see runtime_env vars; the launcher's logging env must go too."""
    src = (ROOT / "third_party/verl/verl/trainer/main_ppo.py").read_text()
    for name in ("VERL_FILE_LOGGER_PATH", "VERL_FILE_LOGGER_APPEND", "TENSORBOARD_DIR", "VLLM_WORKER_MULTIPROC_METHOD",
                 "TORCH_NCCL_TRACE_BUFFER_SIZE", "PYTHONUNBUFFERED", "HYDRA_FULL_ERROR", "CUDA_HOME", "CPATH", "NCCL_P2P_DISABLE"):
        assert f'"{name}"' in src, name


def test_resume_skips_val_before_train(tmp_path):
    """Review: each resumed chain job must not repeat the pre-training evaluation (both arms alike)."""
    rc, out = _dry(tmp_path, f"run_dir={tmp_path / 'fresh'}")
    assert rc == 0 and "trainer.val_before_train=True" in _cmd(out)
    run = tmp_path / "run"
    run.mkdir()
    (run / "latest_checkpointed_iteration.txt").write_text("100")
    (run / "wandb_run_id.txt").write_text("abc12345\n")
    rc, out = _dry(tmp_path, f"resume_dir={run}")
    assert rc == 0 and "trainer.val_before_train=False" in _cmd(out)


def test_ref_model_stays_on_gpu(tmp_path):
    # CPU-offloaded ref init stalled >30 min under Ray on Juno; on-GPU load takes ~5 s.
    rc, out = _dry(tmp_path, f"run_dir={tmp_path / 'run'}")
    assert rc == 0, out
    assert "actor_rollout_ref.ref.fsdp_config.param_offload=False" in _cmd(out)

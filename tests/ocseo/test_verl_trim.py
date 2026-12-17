"""Vendored veRL is trimmed to what training imports, and training's modules still import."""

import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
V = ROOT / "third_party/verl"


def test_verl_non_runtime_dirs_removed():
    for d in ("examples", "tests", "docs", "docker", "scripts", ".github"):
        assert not (V / d).exists(), d


def test_verl_qwen_deepseek_model_modules_removed():
    left = [p.name for p in (V / "verl/models/transformers").glob("*.py")
            if p.stem.startswith(("qwen", "glm", "kimi", "deepseek"))]
    assert not left, left


def test_training_modules_import():
    r = subprocess.run([sys.executable, "scripts/check_verl_imports.py"], cwd=ROOT, capture_output=True, text=True,
                       timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "ok " in r.stdout

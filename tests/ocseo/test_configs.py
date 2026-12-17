"""OLMo-3 arm configs: identical base settings, exact arm table, even minibatches."""

import importlib.util
import pathlib

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("make_ocseo_configs", ROOT / "scripts" / "make_ocseo_configs.py")
gen = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(gen)

FULL, SMOKE = "math_deepmath_ocseo_olmo3", "math_deepmath_ocseo_olmo3_smoke"

EXPECTED_ARMS = {
    # arm: (score, actuator, direction, teacher, lambda>0)
    "grpo": ("none", "global", "soft", "rollout", False),
    "global_entropy": ("none", "global", "soft", "rollout", True),
    "p0": ("p0", "plain", "soft", "rollout", True),
    "random": ("random", "plain", "soft", "rollout", True),
    "kl": ("kl", "plain", "soft", "rollout", True),
    "da_all": ("none", "da", "soft", "rollout", True),
    "da_masked": ("p0", "da", "soft", "rollout", True),
    "da_masked_hard": ("p0", "da", "hard", "rollout", True),
    "da_masked_deadzone": ("p0", "da", "deadzone", "rollout", True),
    "da_masked_fixed_teacher": ("p0", "da", "soft", "fixed", True),
    "da_hybrid": ("p0", "da_hybrid", "soft", "rollout", True),
    "da_masked_flip": ("p0", "da", "soft", "rollout", True),
    "da_masked_signshuffle": ("p0", "da", "soft", "rollout", True),
}


def _load(dirname):
    return {p.stem: yaml.safe_load(p.read_text()) for p in sorted((ROOT / "configs" / dirname).glob("*.yaml"))}


def test_arm_table_kept():
    assert set(gen.ARMS) == set(EXPECTED_ARMS)
    for arm, (score, act, direc, teacher, strong) in EXPECTED_ARMS.items():
        spec = gen.ARMS[arm]
        assert spec[:4] == (score, act, direc, teacher), arm
        assert (max(spec[4].values()) > 0) == strong, arm
    assert gen.SUITE_ARMS == ("grpo", "da_masked")


def test_full_suite_settings():
    cfgs = _load(FULL)
    assert set(cfgs) == {"olmo3_7b_think_grpo", "olmo3_7b_think_da_masked"}
    for c in cfgs.values():
        assert c["method"] == "ocseo" and c["model_path"] == "allenai/Olmo-3-7B-Think"
        assert c["train_dataset"] == "deepmath_filtered_level7_10" and c["val_dataset"] == "amc23,aime24,aime25"
        assert (c["max_prompt_length"], c["max_completion_length"], c["val_max_completion_length"]) == (2048, 16384, 38912)
        assert c["actor_max_token_len_per_gpu"] == 40960
        assert (c["nnodes"], c["n_gpus_per_node"], c["vllm_tensor_parallel_size"]) == (2, 2, 1)
        assert (c["per_device_batch_size"], c["group_size"], c["ppo_mini_batch_size"]) == (16, 8, 16)
        assert (c["total_training_steps"], c["eval_steps"], c["save_steps"]) == (500, 50, 100)
        assert (c["top_p"], c["top_k_sampling"], c["temperature"]) == (1.0, -1, 1.0)
        assert (c["val_n"], c["val_temperature"], c["val_top_p"], c["val_top_k"]) == (12, 0.6, 0.95, 20)
        assert c["privileged_text_source"] == "self_rollout" and c["use_wandb"] is True and "use_" + "swan" + "lab" not in c
        assert (c["seed"], c["shuffle"]) == (1, True)
        assert (c["ocseo_score"], c["ocseo_actuator"], c["ocseo_direction"], c["ocseo_tau_mode"]) == (
            "p0", "da", "soft", "batch_p90")
        assert c["student_enable_thinking"] and c["val_enable_thinking"] and c["teacher_enable_thinking"]
        assert (c["learning_rate"], c["warmup_steps"], c["weight_decay"], c["max_grad_norm"]) == (1e-6, 50, 0.01, 1.0)
        assert (c["kl_loss_coef"], c["epsilon"], c["use_legacy_worker_impl"]) == (0.001, 0.2, "enable")
    g, d = cfgs["olmo3_7b_think_grpo"], cfgs["olmo3_7b_think_da_masked"]
    assert g["ocseo_lambda"] == g["ocseo_alpha"] == g["ocseo_beta"] == 0.0
    assert d["ocseo_lambda"] == d["ocseo_alpha"] == d["ocseo_beta"] == 0.3


def test_arms_differ_only_in_strength_and_names():
    g, d = (_load(FULL)[f"olmo3_7b_think_{a}"] for a in ("grpo", "da_masked"))
    diff = {k for k in g.keys() | d.keys() if g.get(k) != d.get(k)}
    assert diff == {"ocseo_lambda", "ocseo_alpha", "ocseo_beta", "output_dir", "experiment_name"}


def test_smoke_suite_is_full_suite_on_one_node():
    full, smoke = _load(FULL), _load(SMOKE)
    assert set(smoke) == set(full)
    changed = {"nnodes": 1, "total_training_steps": 4, "eval_steps": -1, "save_steps": -1,
               "val_before_train": False, "use_wandb": False}
    for name, c in smoke.items():
        for k, v in changed.items():
            assert c[k] == v, (name, k)
        same = set(full[name]) - set(changed) - {"output_dir", "project_name"}
        assert {k: c[k] for k in same} == {k: full[name][k] for k in same}, name
        assert "olmo3_smoke" in c["output_dir"]


@pytest.mark.parametrize("suite", [FULL, SMOKE])
def test_batch_divides_into_even_minibatches(suite):
    for c in _load(suite).values():
        dp = c["nnodes"] * c["n_gpus_per_node"] // c["vllm_tensor_parallel_size"]
        prompts = c["per_device_batch_size"] * dp
        assert prompts % c["ppo_mini_batch_size"] == 0
        assert (c["ppo_mini_batch_size"] * c["group_size"]) % dp == 0  # per-rank minibatch is whole


def test_only_olmo3_suites_exist():
    assert set(gen.build_all()) == {FULL, SMOKE}
    for d in ("configs", "scripts"):
        leftovers = {p.name for p in (ROOT / d).iterdir() if p.is_dir()} - {FULL, SMOKE, "__pycache__"}
        assert not leftovers, (d, leftovers)


def test_committed_configs_match_generator():
    for suite, files in gen.build_all().items():
        for name, cfg in files.items():
            on_disk = yaml.safe_load((ROOT / "configs" / suite / f"{name}.yaml").read_text())
            assert on_disk == cfg, f"{suite}/{name}.yaml is stale; rerun scripts/make_ocseo_configs.py"

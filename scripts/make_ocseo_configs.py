"""Generate the DA-OCSEO arm configs for OLMo-3-7B-Think.

Both arms share one base dict; only `ocseo_lambda/alpha/beta`, `output_dir` and
`experiment_name` differ (design: identical rollout, length, group size, base GRPO
implementation and optimiser across arms).

Suites
  math_deepmath_ocseo_olmo3        Olmo-3-7B-Think, thinking on, DeepMath level 7-10 with
                                   verified-sibling (self-rollout) success context, 16384-token
                                   training completions, 2 Juno H200 nodes x 2 GPUs, 500 steps;
                                   eval AMC23/AIME24/AIME25 mean@12 every 50 steps, ckpt every 25 (~16 h at ~39 min/step; fits the 2-day job limit).
  math_deepmath_ocseo_olmo3_smoke  the same on one node, 4 steps, no eval/checkpoints/W&B.

Arms
  grpo       OCSEO at zero strength with the scoring pass on (|C| and the d>0 / d<0 entropy
             split are logged; the update is exactly vanilla GRPO).
  da_masked  P0 score, `da` actuator, soft direction, tau = per-batch p90|C|, lambda=alpha=beta=0.3.

The full arm table is kept so other arms can be generated for OLMo-3 later.

Usage:  python scripts/make_ocseo_configs.py      (rewrites configs/<suite>/*.yaml)
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# 64 prompts x 8 rollouts per step = 8 prompts/GPU x 8 GPUs (4 nodes); minibatch 16 prompts => 4 updates/step.
OLMO3 = {
    "use_lora": False,
    "model_path": "allenai/Olmo-3-7B-Think",
    "learning_rate": 1e-6,
    "num_epochs": 30,
    "per_device_batch_size": 8,
    "group_size": 8,
    "ppo_mini_batch_size": 16,
    "max_grad_norm": 1.0,
    "warmup_steps": 50,
    "weight_decay": 0.01,
    "max_train_samples": 60000,
    "total_training_steps": 500,
    "save_steps": 25,
    "eval_steps": 50,
    "logging_steps": 5,
    "rollout_is": "token",
    "rollout_is_threshold": 2.0,
    "max_prompt_length": 2048,
    "max_completion_length": 16384,
    "val_max_completion_length": 38912,
    # Teacher total budget: prompt + sibling (<= ~18k) + response (<= 16k).
    "actor_max_token_len_per_gpu": 40960,
    "temperature": 1.0,
    # Untruncated training sampling: p_t, H_t and C_t are full-softmax quantities, so the
    # rollout law must be the full softmax too. Eval keeps 0.95 / 20.
    "top_p": 1.0,
    "top_k_sampling": -1,
    "student_enable_thinking": True,
    "val_enable_thinking": True,
    "teacher_enable_thinking": True,
    "val_do_sample": True,
    "val_n": 12,
    "val_temperature": 0.6,
    "val_top_p": 0.95,
    "val_top_k": 20,
    # every eval problem in one vLLM batch (smaller batches wait on their longest answer)
    "val_batch_size": 143,
    "privileged_text_source": "self_rollout",
    "privileged_text_mode": "solution_answer",
    "vllm_gpu_memory_utilization": 0.6,
    "vllm_tensor_parallel_size": 1,
    "nnodes": 4,
    "n_gpus_per_node": 2,
    "use_legacy_worker_impl": "enable",
    "kl_loss_coef": 0.001,
    "epsilon": 0.2,
    "data_dir": "./data",
    "train_dataset": "deepmath_filtered_level7_10",
    "val_dataset": "amc23,aime24,aime25",
    "use_wandb": True,
    "project_name": "ocseo-olmo3_7b_think-math_deepmath",
    "val_before_train": True,
    "seed": 1,
    "shuffle": True,
}

SMOKE = {**OLMO3, "nnodes": 1, "total_training_steps": 4, "eval_steps": -1, "save_steps": -1,
         "val_before_train": False, "use_wandb": False,
         "project_name": "ocseo-olmo3_7b_think-math_deepmath-smoke"}

_STRENGTH = {"ocseo_lambda": 0.01, "ocseo_alpha": 0.01, "ocseo_beta": 0.01}
_KNOBS = {"ocseo_tau": 0.05, "ocseo_deadzone": 0.01, "ocseo_score_chunk": 256, "ocseo_score_micro_batch_size": 1}
_ZERO = {"ocseo_lambda": 0.0, "ocseo_alpha": 0.0, "ocseo_beta": 0.0}

# arm -> (score, actuator, direction, teacher, strength, direction control)
ARMS = {
    "grpo": ("none", "global", "soft", "rollout", _ZERO, "none"),  # zero-strength gate == GRPO baseline
    "global_entropy": ("none", "global", "soft", "rollout", _STRENGTH, "none"),
    "p0": ("p0", "plain", "soft", "rollout", _STRENGTH, "none"),
    "random": ("random", "plain", "soft", "rollout", _STRENGTH, "none"),
    "kl": ("kl", "plain", "soft", "rollout", _STRENGTH, "none"),
    "da_all": ("none", "da", "soft", "rollout", _STRENGTH, "none"),
    "da_masked": ("p0", "da", "soft", "rollout", _STRENGTH, "none"),
    "da_masked_hard": ("p0", "da", "hard", "rollout", _STRENGTH, "none"),
    "da_masked_deadzone": ("p0", "da", "deadzone", "rollout", _STRENGTH, "none"),
    "da_masked_fixed_teacher": ("p0", "da", "soft", "fixed", _STRENGTH, "none"),
    # P0 -> da_hybrid isolates the direction rule on I (same beta term on N as P0).
    "da_hybrid": ("p0", "da_hybrid", "soft", "rollout", _STRENGTH, "none"),
    # Falsification of RQ1: does the SIGN of C carry information?
    "da_masked_flip": ("p0", "da", "soft", "rollout", _STRENGTH, "flip"),
    "da_masked_signshuffle": ("p0", "da", "soft", "rollout", _STRENGTH, "shuffle"),
}

SUITE_ARMS = ("grpo", "da_masked")
LAMBDA = 0.3
# The grpo arm runs da_masked's scoring pass at zero strength, so both arms log |C| and the split.
SUITE_SPECS = {
    "grpo": ("p0", "da", "soft", "rollout", _ZERO, "none"),
    "da_masked": ("p0", "da", "soft", "rollout", {"ocseo_lambda": LAMBDA, "ocseo_alpha": LAMBDA,
                                                  "ocseo_beta": LAMBDA}, "none"),
}

PREFIX = "olmo3_7b_think"
SUITES = {
    "math_deepmath_ocseo_olmo3": (OLMO3, "outputs/math_deepmath_ocseo_olmo3/Olmo-3-7B-Think"),
    "math_deepmath_ocseo_olmo3_smoke": (SMOKE, "outputs/math_deepmath_ocseo_olmo3_smoke/Olmo-3-7B-Think"),
}


def _arm_cfg(prefix, base, out_root, arm, spec=None, name_suffix=""):
    score, actuator, direction, teacher, strength, control = spec or ARMS[arm]
    # DA arms: frozen per-batch tau = p90|C| (|C| is heavy-tailed; the median made d a noisy sign).
    tau_mode = "batch_p90" if actuator in ("da", "da_hybrid") else "fixed"
    return {"method": "ocseo", **base,
            "ocseo_score": score, "ocseo_actuator": actuator, "ocseo_direction": direction,
            "ocseo_direction_control": control, "ocseo_tau_mode": tau_mode,
            "ocseo_teacher": teacher, **strength, **_KNOBS,
            "output_dir": f"./{out_root}/{arm}{name_suffix}", "experiment_name": f"{prefix}_{arm}{name_suffix}"}


def build_all() -> dict[str, dict[str, dict]]:
    return {suite: {f"{PREFIX}_{arm}": _arm_cfg(PREFIX, base, out_root, arm, SUITE_SPECS[arm]) for arm in SUITE_ARMS}
            for suite, (base, out_root) in SUITES.items()}


def main() -> int:
    import yaml

    for suite, files in build_all().items():
        cdir = ROOT / "configs" / suite
        cdir.mkdir(parents=True, exist_ok=True)
        for name, cfg in files.items():
            header = f"# Generated by scripts/make_ocseo_configs.py ({suite}). Edit the generator, not this file.\n"
            (cdir / f"{name}.yaml").write_text(header + yaml.safe_dump(cfg, sort_keys=False))
            print(f"wrote configs/{suite}/{name}.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

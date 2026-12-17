# OLMo-3-7B-Think DA-OCSEO on Juno H200 — design

Date: 2026-12-17. Status: approved by the author 2026-12-17. Supersedes the model/data/hardware choices of `2026-12-15-da-ocseo-design.md`
(its method definition, §2–§5, still stands).

## Intent

Train `allenai/Olmo-3-7B-Think` with the repo's GRPO baseline and with the proposed method
(DA-OCSEO, arm `da_masked`) on the repo's DeepMath data, on 4 H200 GPUs of UTD's Juno Slurm
cluster, so the two arms can be compared at 7B scale against the repo's published OLMo-3 GRPO
setup.

Juno is state-owned; Texas law forbids installing, storing, copying or running technology
associated with DeepSeek, Alibaba (Qwen), ByteDance and other covered entities on it. The author
decided (2026-12-17):

- No Qwen model, config, script, figure or result stays in the repo; everything is OLMo-3.
- DeepSeek-R1-written solutions are stripped from the data and never used as context.
- veRL (ByteDance-authored) stays as the training library, trimmed of everything training does not
  import (examples, tests, docs, docker, Qwen/DeepSeek-only model code).
- DeepMath problems and answers stay (author's call; the dataset's origin was raised and accepted).
- Logging moves from SwanLab (a Beijing company's service) to Weights & Biases.
- The repo keeps only GRPO and DA-OCSEO for OLMo-3: the other methods' configs and run scripts
  (RLCSD, RLSD, SDPO, SRPO, OPSD on DeepMath; every `logic_kk` config) are deleted, since they need
  the ground-truth reasoning text that is stripped. Their source code in `src/` stays, unused.

## Goals

1. One OLMo-3 suite with two arms, identical except the OCSEO strength:
   - `grpo`: OCSEO at zero strength (λ=α=β=0) with the scoring pass still on, so |C| and the
     d>0 / d<0 entropy split are logged for GRPO too; the update is exactly vanilla GRPO.
   - `da_masked`: score P0, actuator `da`, direction `soft`, τ = per-batch p90|C|, λ=α=β=0.3.
2. Each arm trains for 500 steps (`trainer.total_training_steps=500`, baked into its config).
   Runs on 2 Juno H200 nodes × 2 GPUs through `sbatch`, survives the 2-day wall limit by resuming
   from its latest checkpoint in a follow-on job, and needs no manual steps between jobs.
3. Every file in the repo outside `third_party/verl` is free of Qwen and other Chinese-model
   references; `third_party/verl` keeps only what training imports.
4. The CPU test suite passes, with its tiny test model switched from Qwen2 to OLMo-3.

## Non-goals

- The other 11 OCSEO arms, the λ screen, the RLCSD baseline arm, the DAPO secondary suite, and
  the other RL methods (RLCSD, RLSD, SDPO, SRPO, OPSD).
  They are removed with the Qwen suites; the generator keeps the arm table so they can be
  regenerated for OLMo-3 later.
- Rewriting git history (old commits still contain Qwen files).
- Replacing veRL.

## Anti-goals

- Any Qwen/DeepSeek weights, tokenizers or R1 text written to disk on Juno.
- The two arms differing in anything but `ocseo_lambda/alpha/beta` (and output/name keys).
- Heavy work on login nodes; venvs, HF cache or checkpoints in `~` (50 GB quota).

## Constraints (Juno, from the orientation slides and `sinfo`/`sacctmgr`)

- `h200` partition: 26 nodes, each 2× H200 NVL 141 GB, 64 cores, 375 GB usable RAM, NDR400
  InfiniBand. 4 GPUs ⇒ 2 nodes. Max 8 nodes/job, 4 running jobs/user, 2-day wall limit.
- `--gres=gpu:2` required; `--mem` must be set (default 64 GB). Fairshare is charged on what is
  allocated, so jobs ask for what they use.
- Storage: `~/work` (1 TB, backed up) for the venv, HF cache, data and kept results;
  `~/scratch` (30 TB, not backed up, purged after 45 days unaccessed) for run directories and
  checkpoints.
- OLMo-3-7B-Think: `Olmo3ForCausalLM`, vocab 100278, context 65536 (YaRN ×8 over 8192), sliding
  window 4096 on 3 of 4 layers, bf16, transformers ≥ 4.57. `pad` (100277) ≠ `eos` (100257).

## Settled setup

| Setting | Value | Source |
|---|---|---|
| Model | `allenai/Olmo-3-7B-Think`, thinking on (student, val, teacher) | repo OLMo-3 baseline |
| Train data | `deepmath_filtered_level7_10`, R1 solution field emptied | repo OLMo-3 baseline; author |
| Val data | `amc23,aime24,aime25`, mean@12, T 0.6, top-p 0.95, top-k 20 | repo OLMo-3 baseline |
| Lengths | prompt 2048, train completion 16384, val completion 38912 | repo OLMo-3 baseline |
| Batch | 64 prompts × 8 rollouts/step (16 prompts/GPU × 4); minibatch 16 prompts ⇒ 4 even updates/step | repo OLMo-3 baseline (8/GPU × 8) |
| Length of run | 500 steps per arm | author |
| Logging | Weights & Biases (`WANDB_API_KEY` read from the repo-root `.env`, gitignored, mode 600; never committed or printed) + local `metrics.jsonl`/TensorBoard | author |
| Optimiser | lr 1e-6, warmup 50, wd 0.01, grad clip 1.0, KL-loss 0.001, ε 0.2 | repo OCSEO common |
| Train sampling | T 1.0, top-p 1.0, top-k −1 (full softmax, OCSEO requirement) | OCSEO design |
| Success context | `self_rollout`: a verified-correct sibling of the same prompt; none ⇒ abstain | author |
| Teacher budget | `actor_max_token_len_per_gpu` 40960 (prompt + sibling ≤ 18k + response ≤ 16k) | builder call |
| Topology | `nnodes` 2, `n_gpus_per_node` 2, vLLM TP 1, legacy FSDP2 worker | author (4 H200) |
| Seed | 1, shuffled prompts (both arms see the same order) | OCSEO pilot |
| Eval / save | eval every 50 steps; checkpoint every 100; keep best-evaluated (among checkpointed steps) + latest | author (save 100) |

## Approaches considered

**Multi-node launch.**
1. *Ray cluster started inside one `sbatch` job (chosen).* `srun` starts a Ray head on the
   first node and a worker on the second; the launcher runs on the head with
   `trainer.nnodes=2`. This is veRL's documented Slurm recipe and keeps one job per run.
2. *Single node, 2 H200.* Simpler, no cross-node NCCL, but half the GPUs the author asked for.
   Kept only as the smoke-test layout.
3. *Separate Slurm jobs per node joined by hand.* Fragile under the scheduler; rejected.

**Surviving the 2-day limit.**
1. *Chained jobs (chosen).* Each job, at start, submits its successor with
   `--dependency=afterany:$SLURM_JOB_ID`, and passes `resume_dir=<run dir>` so the launcher's
   existing `trainer.resume_mode=auto` path continues from the last checkpoint. A job that
   finds the run finished (or `total_training_steps` reached) submits nothing.
2. *`--requeue` + `--signal`.* Depends on cluster requeue policy we cannot see; rejected.

**Stripping R1 text.**
1. *Stream the parquet from the HF hub into memory, empty `extra_info.solution`, write only the
   stripped file (chosen).* Nothing with R1 text is written to disk.
2. *`hf_hub_download` then rewrite.* Leaves the original in the HF cache; rejected.

**veRL trimming.**
1. *Delete `examples/`, `tests/`, `docs/`, `docker/`, CI files and model modules only reachable
   for Qwen/DeepSeek architectures; keep any core module training imports even if it names
   Qwen in a dispatch table (chosen).* Verified by an import check of every module the
   launcher reaches plus the CPU tests.
2. *Leave veRL untouched / replace veRL.* Author chose trimming.

## What changes

1. **Removed:** every config and run script in `configs/logic_kk`, `configs/math_deepmath` and
   their `scripts/` folders (Qwen and non-OCSEO OLMo-3 alike); the suites
   `math_dapo`, `math_deepmath_ocseo`, `_screen`, `_1gpu_smoke/_calib/_pilot` with their run
   scripts; the 1-GPU pilot queue, prune watcher and Qwen-specific early-stop wiring;
   `assets/training_dynamics_qwen3_8b.png`; Qwen results, rows and prose in `README.md`,
   `docs/RLCSD_README.md`, `docs/ocseo/*` (the Qwen-pilot change report and its PDF are
   deleted); the DAPO data-prep path.
2. **Generator** (`scripts/make_ocseo_configs.py`) builds `configs/math_deepmath_ocseo_olmo3/`
   (`olmo3_7b_think_{grpo,da_masked}.yaml`) and a 1-node 2-GPU smoke suite
   (`configs/math_deepmath_ocseo_olmo3_smoke/`, a few steps, no eval/checkpoints). Arm table kept.
   A test asserts the per-rank batch is a multiple of the per-rank minibatch.
3. **Launcher** (`scripts/_run_verl.sh`): new `nnodes` key (default 1) passed to
   `trainer.nnodes`; DP size = `nnodes × n_gpus_per_node / TP`; default `model_path` becomes
   OLMo-3; a `RAY_ADDRESS` already set in the environment is used as-is; SwanLab options, run-id
   discovery and resume are replaced by W&B (`trainer.logger=[console,wandb,tensorboard]`, a run id
   stored in the run dir and reused with `WANDB_RESUME=must` on resume); `privileged_text_source`
   default becomes `self_rollout`; `swanlab` leaves the requirements, `wandb` stays.
4. **Slurm** (`slurm/ocseo_olmo3_h200.sbatch` + `slurm/submit.sh <arm>`): partition `h200`,
   2 nodes, 1 task/node, `--gres=gpu:2`, 32 CPUs, 300 GB per node, 2-day limit; loads CUDA,
   activates the venv, sets `HF_HOME` under `~/work`, run dirs under `~/scratch`, starts Ray,
   launches, chains the successor; at the end of a finished run copies the best checkpoint and
   logs to `~/work`. A smoke variant: 1 node, 2 GPUs, `dev`-length time limit on `h200`.
5. **Environment**: `slurm/setup_env.sbatch` builds the venv in `~/work/envs/ocseo` from
   `requirements-ocseo-gpu.txt` on a compute node, then downloads OLMo-3 and the stripped data
   into `~/work`. Version pins are rechecked for Olmo3 support in vLLM (bump vLLM if 0.10.1
   lacks `Olmo3ForCausalLM`, keeping transformers ≥ 4.57).
6. **Data** (`scripts/download_data.py`): streams and strips R1 solutions (approach above) for
   the train and val sets (`deepmath_filtered_level7_10`, `amc23`, `aime24`, `aime25`); no other
   datasets offered.
7. **Tests**: tiny model in `test_actor_integration.py` becomes `Olmo3Config/Olmo3ForCausalLM`;
   config tests target the OLMo-3 suites; new test that the zero-strength `grpo` arm equals the
   repo's `vanilla` loss on the same batch (review finding 4); new core test that a non-normalised
   (zero-filled) score row abstains (review finding 2 guard).
8. **Docs**: README and the 2026-12-15 spec/plan updated to OLMo-3 / H200 / self-rollout context;
   a "Running on Juno" section (setup, smoke, submit, monitor, resume, where outputs land).

## Left to the builder

- Exact veRL files to delete, decided by the import check.
- Ray port numbers, NCCL/IB environment variables, CPU and memory per node within the limits above.
- Whether the scoring pass needs the response-slice memory optimisation (decided by the smoke run's
  peak memory; only if it does not fit).
- Wording of the doc edits.

## Risks

- vLLM 0.10.1 may not load `Olmo3ForCausalLM`; a version bump can ripple into torch/flash-attn pins.
- W&B needs outbound HTTPS from compute nodes; if Juno blocks it, runs fall back to
  `WANDB_MODE=offline` and are synced from a login node with `wandb sync`.
- Step time is unknown at 16k tokens on 4 H200 (rollout + two scoring forwards); the smoke run
  measures it. The full run spans several chained 2-day jobs, and the H200 queue is busy.
- With self-rollout context, groups with exactly one correct rollout abstain for that rollout;
  hard DeepMath 7–10 problems may give few score-valid tokens early in training.

## Calls made by the designer (check these)

- Batch 64 prompts/step to match the repo's published OLMo-3 GRPO run; the arms still differ
  from that run in sampling (full softmax) and context source, so results are reported as
  grpo vs da_masked under identical settings, not as a reproduction of the published numbers.
- Teacher budget 40960 tokens; smoke-test layout 1 node × 2 GPUs.
- veRL's SwanLab tracking backend is left in place if a core module imports it, but never enabled.

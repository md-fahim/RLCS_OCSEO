<div align="center">

# DA-OCSEO

### Directionally Adaptive Outcome-Conditioned Selective Entropy Optimization for RL on reasoning models

*Entropy regularization that learns, token by token, whether exploring more or committing harder is what leads to success.*

**Status:** implementation complete and tested · single-GPU pilot running · no accuracy results yet

</div>

---

## The idea in one paragraph

Entropy bonuses in RL for LLM reasoning push the policy toward **more** exploration everywhere, or at
hand-picked positions. That ignores which way entropy *should* move at a given token. Sometimes the
right move is to spread probability over alternatives; sometimes it is to commit to the action that
leads to success. **DA-OCSEO derives that direction from the model itself.** At each token of a
successful rollout it compares the policy's ordinary next-token distribution $p_t$ with the
distribution $\hat q^+_t$ the same model produces when it is shown a successful solution. The alignment
$C_t$ between that shift and the entropy gradient says whether raising entropy at this token raises
the chance of success. The regularizer then **raises entropy where $C_t > 0$ and lowers it where
$C_t < 0$**, on top of an unchanged GRPO update.

## Main contributions

1. **An outcome-conditioned direction for entropy.** A per-token score
   $C_t = \langle \hat q^+_t - p_t,\ \nabla_z H(p_t) \rangle$, with a proposition showing that $C_t$ is,
   up to a positive factor, the first-order effect of an entropy step on the probability of success.
2. **A directionally adaptive regularizer.** $d_t = \tanh(C_t/\tau)$ signs a selective entropy term.
   It is frozen from $\pi_{\text{old}}$, applied to the current differentiable entropy, and restricted
   to tokens of successful rollouts selected by the P0 mask.
3. **An efficient, exact implementation in veRL.** One no-grad scoring pass per update reduces the
   full vocabulary in position chunks to a few scalars per token. Normalization is correct under
   FSDP data parallelism, and the regularizer abstains wherever no usable score exists.
4. **A falsification-ready experiment suite.** 13 arms isolate each design choice, including
   **sign-flip** and **sign-shuffle** controls that test whether the *sign* of $C_t$ carries
   information, plus a zero-strength gate that reproduces GRPO exactly.
5. **A first empirical finding.** $|C_t|$ is extremely heavy-tailed (median about $10^{-6}$, 90th
   percentile about $0.07$), so the temperature $\tau$ must be set from the tail, not the median. See
   [Status and first measurements](#status-and-first-measurements).

## Method

### Notation

For a prompt $x$, the policy $\pi_{\text{old}}$ samples $G=8$ rollouts that a verifier scores with a
binary reward. At position $t$ of a rollout with history $h_t$ and emitted token $y_t$:

| Symbol | Meaning |
|---|---|
| $p_t = \pi_{\text{old}}(\cdot \mid h_t)$ | ordinary next-token distribution |
| $\hat q^+_t = \pi_{\text{old}}(\cdot \mid h_t, \text{success context})$ | the same model prompted with a successful solution, a proxy for the success-conditioned distribution |
| $H(p) = -\sum_a p(a)\log p(a)$ | entropy |
| $e_t = \nabla_z H(p_t) = -p_t \odot (\log p_t + H(p_t))$ | entropy gradient in logit space |
| $C_t = \langle \hat q^+_t - p_t,\ e_t \rangle$ | **alignment**: does the success context move $p_t$ along the entropy gradient? |
| $\langle\cdot\rangle_+$ | mean over valid tokens of **successful** rollouts |

### Why $C_t$ is the right direction

Let $Q(a)$ be the probability of eventually succeeding after emitting $a$, and
$V = \sum_a p(a)\,Q(a)$. By Bayes, the success-conditioned distribution is
$q^+(a) = p(a)\,Q(a)/V$. Then

$$\big\langle \nabla_z V,\ \nabla_z H(p) \big\rangle \;=\; V \cdot C, \qquad C = \langle q^+ - p,\ e \rangle .$$

So **$C_t > 0$ exactly when a small step that raises entropy also raises the probability of success**,
and $C_t < 0$ when committing harder is what helps. The identity is checked numerically in
`tests/ocseo/test_core.py::test_alignment_identity`.

<div align="center">
  <img src="assets/ocseo/worked_example.png" width="92%" alt="Two bar charts of p and q-hat-plus for two actions. Left: success depends on the less likely action, q-hat-plus spreads out, C = +0.1276, raise entropy. Right: success depends on the likely action, q-hat-plus sharpens, C = -0.0758, lower entropy."/>
</div>

*The proposal's §5.1 example, computed with the repo's own kernel. Same policy $p=(0.7,\,0.3)$ in
both panels. When success depends on the less likely action, the success context spreads probability
out, so $C>0$ and entropy should rise. When success depends on the likely action, it sharpens, so
$C<0$ and entropy should fall.*

### The regularizer

$$\mathcal{L} \;=\; \mathcal{L}_{\text{GRPO}} \;-\; \lambda\, \big\langle\, I_t\, d_t\, H_\theta(\cdot \mid h_t) \,\big\rangle_+,
\qquad d_t = \tanh(C_t/\tau),$$

- **Selective (P0 mask).** $I_t = \mathbb{1}\big[\hat q^+_t(y_t) > \text{mean}_s\, \hat q^+_s(y_s)\big]$
  keeps the tokens the success context endorses more than average along the trajectory.
- **Frozen targets, live entropy.** $I_t$, $C_t$, $d_t$ and $\tau$ are computed once from
  $\pi_{\text{old}}$ under `no_grad`. Only $H_\theta$, the current entropy, carries gradient.
- **Scale from the tail.** $\tau$ is the 90th percentile of $|C_t|$ over the batch. Strong-signal
  tokens get $|d_t| \approx 0.76$, and noise-level $C_t$ gets $d_t \approx 0$.
- **Safe by construction.** Failed rollouts, truncated success contexts and non-finite scores
  contribute nothing. With $\lambda = 0$ the update equals GRPO's (checked by
  `test_zero_strength_reproduces_baseline_update`).

### One training step

```mermaid
flowchart LR
    A["Prompt + G=8 rollouts<br/>from π_old"] --> B["Verifier reward<br/>GRPO advantages"]
    A --> C["Scoring pass (no_grad)<br/>p_t: ordinary prompt<br/>q̂⁺_t: success-context prompt"]
    C --> D["Per token, vocab-chunked:<br/>P0 mask I_t · alignment C_t<br/>d_t = tanh(C_t / τ)"]
    D --> E["Frozen weights<br/>w_t = −λ · I_t · d_t"]
    B --> F["Loss = L_GRPO + Σ w_t · H_θ,t / N₊"]
    E --> F
    F --> G["Optimizer step"]
```

The success context $q^+$ is a verified-correct sibling rollout of the same prompt (the policy's
own success). A rollout with no correct sibling abstains: it gets no auxiliary term, but stays in
the GRPO update.

## Experiment design

**Setup:** `allenai/Olmo-3-7B-Think` (thinking mode) trained on DeepMath difficulty 7–10 and evaluated
on AMC23, AIME24 and AIME25 with mean@12 (T 0.6, top-p 0.95, top-k 20). Only the problems and answers
of DeepMath are used: the dataset's reference solutions are emptied when the data is downloaded.

| Setting | Value |
|---|---|
| Batch | 64 prompts × 8 rollouts per step, 4 minibatch updates per step |
| Lengths | prompt 2048, training completion 16384, eval completion 38912 tokens |
| Optimiser | lr 1e-6, warmup 50, weight decay 0.01, grad clip 1.0, KL loss 1e-3, clip ε 0.2 |
| Training sampling | T 1.0, top-p 1, top-k off (the full softmax that $p_t$, $H_t$, $C_t$ are defined on) |
| Length of run | 500 steps per arm; eval every 50, checkpoint every 100 |
| Hardware | 2 Juno H200 nodes × 2 GPUs, vLLM TP 1, FSDP2 |

| Arm | What it tests |
|---|---|
| `grpo` | baseline: the scoring pass runs (so $\lvert C\rvert$ and the entropy split are logged), at zero strength, so the update is exactly GRPO's |
| **`da_masked`** | **the method:** P0 mask × direction $d_t$, $\tau$ = per-batch 90th percentile of $\lvert C\rvert$, λ = α = β = 0.3 |

The two arms differ only in λ, α, β and their names. Both configs are generated by
`scripts/make_ocseo_configs.py`, which also keeps the full table of ablation arms (global entropy,
random / KL masks, hard / dead-zone directions, fixed teacher, sign-flip and sign-shuffle controls),
so those can be generated for OLMo-3 later. Tests check that the configs match the generator.

**Why τ = p90 |C| and λ = 0.3.** In an earlier small-model smoke run, the median of $|C_t|$ swung over
three orders of magnitude between steps while its 90th percentile stayed steady, so a median τ made
$d_t$ a noisy sign. In a 20-step calibration, λ = 0.03 and 0.1 left entropy and reward unchanged, so
the runs use λ = 0.3.

## Running on Juno

The scripts in `slurm/` run everything on the `h200` partition. Run them from the repo root on a
login node: they only submit jobs.

1. **W&B key.** Put `WANDB_API_KEY=<key>` in `.env` at the repo root (`chmod 600 .env`). The file is
   gitignored; the launcher loads it before shell tracing starts, and Ray's printed settings show it
   as `<redacted>`. Without a key, runs log to W&B offline (`wandb sync <run dir>/wandb` later).
2. **Environment, model and data (once):** `sbatch slurm/setup_env.sbatch`. On one H200 node it
   builds `~/work/envs/ocseo`, downloads OLMo-3 into `~/work/hf`, downloads the parquet files with
   their solutions stripped into `~/work/ocseo/data/verl`, links `data -> ~/work/ocseo/data`, and
   checks that vLLM can load `Olmo3ForCausalLM`.
3. **Smoke test:** `bash slurm/submit.sh grpo --smoke` (then `da_masked`). One node, 4 steps, no eval
   or checkpoints. The job log prints the wall time and peak GPU memory.
4. **Training:** `bash slurm/submit.sh grpo` and `bash slurm/submit.sh da_masked`. Each job queues its
   own successor (`afterany`), and the successor resumes from the latest checkpoint, so a run spans
   as many 2-day jobs as it needs. The chain stops when the run reaches its step count, after two
   jobs in a row that add no checkpoint, or after 12 jobs.
5. **Stop a chain:** `scancel -n ocseo-<arm>` (cancelling only the running job starts its queued
   successor).
6. **Monitor:** `squeue -u $USER`; the W&B project `ocseo-olmo3_7b_think-math_deepmath`;
   `tail -f <run dir>/train_log.txt`. Job logs are in `<run dir>/slurm/`.
7. **Restart a stopped chain:** `sbatch --job-name=ocseo-<arm> --output=<run dir>/slurm/%x-%j.out
   --export=ALL,REPO=$PWD,ARM=<arm>,RUN_DIR=<run dir>,CHAIN_INDEX=0,PREV_START_STEP=-1,STALLS=0
   slurm/ocseo_olmo3_h200.sbatch`.
8. **Outputs:** run directories are `~/scratch/ocseo_olmo3/<arm>/<timestamp>/` (scratch is not backed
   up and is purged after 45 days). When a run finishes, scratch keeps its best-evaluated and latest
   checkpoints, and the best checkpoint plus logs, metrics and TensorBoard files are copied to `~/work/ocseo/results/<arm>/<timestamp>/`.

**CPU tests and configs:**

```bash
PYTHONPATH=.:third_party/verl python -m pytest tests -q
python scripts/make_ocseo_configs.py
python scripts/check_verl_imports.py     # guards the trimmed vendored veRL
```

## Where the code is

```
src/ocseo/core.py          scores (P0, KL, C_t, entropy), masks, direction, weights: framework-neutral
src/ocseo/actor.py         settings, frozen targets, tau rule, DDP-correct denominator, metrics
src/ocseo/contexts.py      success contexts from verified sibling rollouts
src/self_distill_main.py   success-context routing for loss_mode=ocseo
third_party/verl/.../dp_actor.py   frozen scoring pass + auxiliary loss inside veRL's FSDP actor
scripts/make_ocseo_configs.py      arm configs (full 2-node suite and 1-node smoke suite)
scripts/_run_verl.sh       config -> veRL command (multi-node, W&B, resume, DRY_RUN=1 to print only)
scripts/download_data.py   train/eval parquet, solutions stripped in memory
scripts/prune_checkpoints.py       keep the best-evaluated and latest checkpoint of a finished run
slurm/                     Juno jobs: setup, smoke, chained 2-node training, submit helper
tests/                     CPU tests, incl. end-to-end update_policy on a tiny OLMo-3
```

Training logs include `ocseo/selected_frac`, `ocseo/abstain_frac`, `ocseo/tau`,
`ocseo/abs_alignment_p50` / `_p90`, `ocseo/weight_mass`, the d > 0 / d < 0 entropy split
`ocseo/entropy_dpos_mean` / `_dneg_mean`, and `ocseo/score_time_s`.

## Built on RLCSD and veRL

This repository is a fork of [RLCSD](https://arxiv.org/abs/2606.11709) (Reinforcement Learning with
Contrastive On-Policy Self-Distillation). DA-OCSEO reuses its veRL-based training stack, its DeepMath
data and its context machinery. Configs for the other RLCSD methods were removed, because they need
the reference solutions this setup strips; their source code is still in `src/`. The original
README is in [docs/RLCSD_README.md](docs/RLCSD_README.md). The training framework is
[veRL](https://github.com/volcengine/verl), vendored in `third_party/verl` and trimmed to what
training imports.

DA-OCSEO is the work of [md-fahim](https://github.com/md-fahim).

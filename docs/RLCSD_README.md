> This is a shortened copy of the upstream RLCSD README, kept for its method description. Its install, data, run and results sections, and the figures that report results, were removed from this fork: the configs they referred to were deleted, and the reported results are in the paper. The DA-OCSEO work in this fork is described in the [main README](../README.md).

<div align="center">

# RLCSD: Reinforcement Learning with Contrastive On-Policy Self-Distillation

[![Paper](https://img.shields.io/badge/Paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2606.11709)  [![Dataset](https://img.shields.io/badge/Dataset-%23FFD14D?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/datasets/Leyiii/RLCSD)

</div>

## Introduction

On-policy self-distillation (OPSD) gives reasoning models dense, token-level
supervision by aligning the student's distribution with a teacher distribution
conditioned on privileged context, typically a verified solution. This context
can also favor shorter, more assertive phrasing and suppress exploratory
reasoning. We call this **privilege-induced style drift**: the resulting
signal concentrates on **style tokens** and dilutes supervision on
**task-bearing tokens**, contributing to premature response-length shrinkage
and, in some methods, training instability.

**RLCSD** contrasts the teacher–student gaps under a correct and an incorrect
reference solution, presented with the same prompt template. This suppresses
shared stylistic shifts and makes the remaining token-level signal more
focused on task correctness. RLCSD uses that signal to modulate the
verifier-derived GRPO advantage while preserving its update direction.

The paper reports math results on DeepMath (evaluated on AMC23, AIME24 and AIME25) and logical
reasoning results on Knights & Knaves; see [arXiv:2606.11709](https://arxiv.org/abs/2606.11709).

## Method overview

<p align="center">
  <img src="../assets/method_pipeline.png" width="95%" alt="Figure 3: rollout sampling, contrastive token-level signal, and verifier-anchored two-path optimization"/>
</p>

Figure 3 illustrates the self-rollout option for the positive hint. **The main
experiments use dataset-provided ground-truth reasoning traces (GT CoT)** as
positive hints; incorrect student rollouts supply the negative hints. RLCSD's
teacher is initialized from the same pretrained checkpoint as the student and
**kept fixed throughout training**.

For each query we run three stages:

1. **Rollout sampling and outcome evaluation.** Sample G student rollouts,
   score them with a binary rule-based verifier, and partition them into
   correct (𝒢⁺) and incorrect (𝒢⁻) subsets. The verifier outcomes provide
   the group-relative advantage A<sub>ORM</sub>.
2. **Contrastive token-level signal.** Pair a correct reference y\*<sub>c</sub>
   with K incorrect student rollouts y\*<sub>w,k</sub> from the same query.
   Both branches use an identical reference-solution template, including the
   reasoning trace and final answer. Compute

   ```
   p_c,t   = π_T(y_t | x, y*_c, y_<t)
   p_w,k,t = π_T(y_t | x, y*_{w,k}, y_<t)
   e_ctr,t = log(p_c,t) − log((1/K) Σ_{k=1}^K p_w,k,t)
   ```

   **Average negative-hint probabilities before taking the logarithm** to
   reduce sensitivity to individual error types. **Exclude the target
   rollout from every rollout-derived hint pool**: negatives come from
   𝒢⁻ ∖ {y}; optional self-rollout positives come from 𝒢⁺ ∖ {y}.
3. **Verifier-anchored modulation and two-path loss.** Set
   r<sub>t</sub> = λ tanh(e<sub>ctr,t</sub> / τ) and select tokens with
   |r<sub>t</sub>| > δ. Add the modulation to A<sub>ORM</sub> and clamp at
   zero to prevent a reversal of the verifier's update direction. Within
   each rollout, independently average the PPO clipped objective over the
   unmodulated and modulated token sets, weighting the latter by η; omit
   an empty path. Average across rollouts and queries, and minimize the
   negative of this objective. Independent normalization prevents the
   selected tokens (roughly 20%–30%) from being diluted by the other tokens.

See Sections 3.3–3.6 for the construction and loss, Section 4.4 for component
ablations, and Appendix F for hyperparameter sensitivity. The paper uses
**K = 4, τ = 1.3, λ = 0.5, δ = 0.02, and η = 0.5**.

## Methods supported in this repo

Each YAML config selects a method via the `method:` key. Implementations live in
`third_party/verl/verl/trainer/ppo/core_algos.py` (loss) and
`src/self_distill_main.py` (RLCSD/ECTR rollout-side data path).

| Key          | Method                                                                                   | Reference                                                                  |
|--------------|------------------------------------------------------------------------------------------|----------------------------------------------------------------------------|
| `grpo`       | Group Relative Policy Optimization — verifier-only RLVR baseline.                        | Shao et al., 2024 — [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)   |
| `opsd`       | On-policy self-distillation with dense forward-KL distillation and per-token KL clipping. | Zhao et al., 2026 — [arXiv:2601.18734](https://arxiv.org/abs/2601.18734) |
| `sdpo`       | Dense distillation using Jensen–Shannon divergence (mode-balancing variant of OPSD).     | Hübotter et al., 2026 — [arXiv:2601.20802](https://arxiv.org/abs/2601.20802) |
| `srpo`       | Sample-level routing: GRPO on correct rollouts, SDPO-style distillation on failed ones.  | Li et al., 2026 — [arXiv:2604.02288](https://arxiv.org/abs/2604.02288)     |
| `rlsd`       | Per-token sampled-token distillation gap used to *modulate* A<sub>ORM</sub>.             | Yang et al., 2026 — [arXiv:2604.03128](https://arxiv.org/abs/2604.03128)   |
| `rlcsd`      | **This work** — contrastive cancellation across symmetric positive/negative hints, then K-marginalized and integrated as a verifier-anchored A<sub>ORM</sub> modulation. | this repo                                                                  |
| `opsd_ectr`  | OPSD + the contrastive construction grafted onto its dense distillation target (plug-in study, §4.3 of the paper). | this repo                                                                  |
| `rlsd_ectr`  | RLSD + the contrastive construction grafted onto its scalar modulation (plug-in study, §4.3 of the paper). | this repo                                                                  |

The two `_ectr` variants are **not new training methods on their own**; they
exist to show that the contrastive principle behind RLCSD is general (§4.3 of the paper).

In this fork these methods' code is kept, but their configs were removed: they need the dataset's
reference solutions, which this fork strips. Only `grpo` and `ocseo` configs ship (see the main README).

## Built on verl

The vendored fork under `third_party/verl/` is based on
[verl](https://github.com/volcengine/verl) ([Sheng et al., 2024](https://arxiv.org/abs/2409.19256)).
RLCSD-specific extensions live in:

- `third_party/verl/verl/trainer/ppo/core_algos.py` — new policy losses
  registered via `@register_policy_loss("rlcsd" | "opsd_ectr" | "rlsd_ectr")`
- `third_party/verl/verl/workers/{actor,utils}/` — minor plumbing for the
  positive/negative teacher batches required by the RLCSD data path

## Citation

If you use this code or the released RLCSD method, please cite:

```bibtex
@article{pan2026rlcsd,
  title={RLCSD: Reinforcement Learning with Contrastive On-Policy Self-Distillation},
  author={Pan, Leyi and Tao, Shuchang and Zhai, Yunpeng and Zhang, Lingzhe and Liu, Zhaoyang and Ding, Bolin and Liu, Aiwei and Wen, Lijie},
  journal={arXiv preprint arXiv:2606.11709},
  year={2026}
}
```

1. **Setup.** Superseded by the 2026-12-17 design: OLMo-3-7B-Think on DeepMath 7–10 with a verified-sibling (self-rollout) context, 2 Juno H200 nodes × 2 GPUs.
2. **GRPO baseline.** `grpo` is `ocseo` at zero strength on the same legacy worker. The repo's own `grpo` runs on a different worker implementation.
3. **Teacher.** The main teacher is π_old: the live weights, scored before the first optimizer step. The fixed-teacher arm uses a frozen copy of the initial weights.
4. **Denominator.** ⟨·⟩₊ counts every valid token of successful rollouts, including abstained ones, which contribute 0.
5. **Global-entropy arm.** It applies to all rollouts, not only successful ones.
6. **Random mask.** It selects the same number of positions per trajectory as P0.
7. **GPUs and batch size.** Superseded: 4 H200 (2 nodes × 2), 64 prompts × 8 rollouts per step; `_run_verl.sh` takes the data-parallel size from `nnodes × n_gpus_per_node / TP`.
8. **Seeds.** `seed` sets the dataloader seed and the random-mask seed. vLLM sampling stays unseeded, as in the repo.
9. **λ.** λ = α = β = 0.3 for `da_masked`, chosen after a 20-step calibration (0.03 and 0.1 showed no effect).
10. **RLCSD arm.** Removed: it needs the dataset's reference solutions, which are stripped.
11. **Not done.** The optional auxiliary gradient-norm metric from the design was dropped; `ocseo/weight_mass` takes its place.

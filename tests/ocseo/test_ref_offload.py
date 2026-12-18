from omegaconf import OmegaConf

from verl.workers.fsdp_workers import ref_param_offload


def test_ref_offload_follows_config():
    assert ref_param_offload("ref", OmegaConf.create({"param_offload": False})) is False
    assert ref_param_offload("ref", OmegaConf.create({"param_offload": True})) is True


def test_actor_role_never_gets_ref_offload():
    assert ref_param_offload("actor", OmegaConf.create({"param_offload": True})) is False


def test_ref_offload_defaults_on_when_unset():
    assert ref_param_offload("ref", OmegaConf.create({})) is True


def test_stage_full_state_moves_tensors_and_keeps_others():
    import torch

    from verl.utils.fsdp_utils import stage_full_state

    full = {"w": torch.ones(3), "step": 7}
    out = stage_full_state(full, "meta")
    assert out["w"].device.type == "meta" and out["step"] == 7


def test_fsdp2_mixed_precision_does_not_cast_forward_inputs():
    # OLMo-3 returns fp32 rotary cos/sin; FSDP2 casts inputs on forward but not on checkpoint recompute,
    # which raised CheckpointError (bf16 saved vs fp32 recomputed) in the first actor update.
    import torch

    from verl.workers.fsdp_workers import fsdp2_mixed_precision

    p = fsdp2_mixed_precision(torch.bfloat16, torch.float32)
    assert p.cast_forward_inputs is False
    assert p.param_dtype == torch.bfloat16 and p.reduce_dtype == torch.float32

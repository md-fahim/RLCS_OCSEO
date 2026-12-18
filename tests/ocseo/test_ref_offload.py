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

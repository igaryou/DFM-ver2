import copy

import pytest
import torch

from checkpoint import validate_cfg_checkpoint
from config import load_config
from discrete_flow_maps import source_supervision_active
from model import DiscreteFlowMapModel


CONFIG = "configs/cityscapes/original/psd/joint_crossflow_cfg_256x512_800ep.yaml"


def small_model(shared, factor=1):
    config = load_config(CONFIG, [
        f"cfg.uncond_image.share_image_encoder={str(shared).lower()}"
    ])
    model = copy.deepcopy(config["model"])
    model.update(in_channels=3, cfg=config["cfg"], state_size=(8, 8),
                 fusion_channels=8, rrdb_blocks=1, rrdb_growth_channels=4,
                 state_downsample_factor=factor)
    model["unet"].update(base_channels=8, channel_mults=[1], num_res_blocks=1,
                         attention_levels=[], num_heads=1, time_embedding_dim=16)
    return config, model, DiscreteFlowMapModel(model)


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("factor", [1, 2])
def test_rrdb_unconditional_embedding_gradients_and_checkpoint(shared, factor):
    config, model_config, endpoint = small_model(shared, factor)
    assert endpoint.pos_UNet.shape == (3, 8 * factor, 8 * factor)
    image = torch.randn(2, 3, 8 * factor, 8 * factor)
    conditional = endpoint.encode_image(image)
    feature = endpoint.condition_image_feature(conditional, torch.ones(2, dtype=torch.bool))
    assert feature.shape == (2, 8, 8, 8)
    torch.testing.assert_close(feature[0], feature[1])
    feature.square().mean().backward()
    assert endpoint.pos_UNet.grad.abs().sum() > 0
    encoder = endpoint.image_encoder if shared else endpoint.uncond_image_projection
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in encoder.parameters())
    if not shared:
        assert all(p.grad is None or not p.grad.any() for p in endpoint.image_encoder.parameters())
    state = endpoint.state_dict()
    if shared:
        assert not any(k.startswith("uncond_image_projection.") for k in state)
    validate_cfg_checkpoint({"model": state, "config": config}, config, "test.pt")
    restored = DiscreteFlowMapModel(model_config)
    restored.load_state_dict(state)
    actual = restored.unconditional_image_feature(2, (8, 8), dtype=torch.float32, device=torch.device("cpu"))
    torch.testing.assert_close(actual, feature)
    opposite = copy.deepcopy(config)
    opposite["cfg"]["uncond_image"]["share_image_encoder"] = not shared
    with pytest.raises(RuntimeError, match="mismatch"):
        validate_cfg_checkpoint({"model": state, "config": config}, opposite, "test.pt")


def test_align_starts_at_displayed_epoch_400():
    config = load_config(CONFIG)
    supervision = config["source"]["supervision"]
    assert supervision["weight"] == 0.10
    assert not source_supervision_active(supervision, 398)
    assert source_supervision_active(supervision, 399)


@pytest.mark.parametrize("shared", [False, True])
def test_normal_embedding_initialization_is_seeded_and_configurable(shared):
    _, model_config, _ = small_model(shared)
    model_config["cfg"]["uncond_image"].update(init="normal", init_std=0.1)
    torch.manual_seed(42)
    first = DiscreteFlowMapModel(model_config)
    torch.manual_seed(42)
    second = DiscreteFlowMapModel(model_config)
    torch.testing.assert_close(first.pos_UNet, second.pos_UNet)
    assert first.pos_UNet.std().item() == pytest.approx(0.1, rel=0.2)
    assert first.pos_UNet.requires_grad
    model_config["cfg"]["uncond_image"]["init"] = "zeros"
    zero = DiscreteFlowMapModel(model_config)
    assert torch.count_nonzero(zero.pos_UNet) == 0


@pytest.mark.parametrize("value", ["0", "-0.1", "true", ".nan"])
def test_invalid_init_std(value):
    with pytest.raises(ValueError, match="init_std"):
        load_config(CONFIG, [f"cfg.uncond_image.init_std={value}"])


@pytest.mark.parametrize("override", [
    "cfg.uncond_image.channels=128",
    "model.image_encoder.type=swin",
    "cfg.uncond_image.share_image_encoder=invalid",
])
def test_rrdb_config_rejects_incompatible_inputs(override):
    with pytest.raises(ValueError):
        load_config(CONFIG, [override])


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("mask", [[False, False, False], [True, True, True], [False, True, False]])
def test_routed_rrdb_matches_outputs_gradients_and_adamw(shared, mask):
    _, _, original = small_model(shared)
    original = original.double()
    routed = copy.deepcopy(original)
    image = torch.randn(3, 3, 8, 8, dtype=torch.float64)
    optimizers = [torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.01)
                  for m in (original, routed)]
    # Initialize momentum with both branches before testing a skipped branch.
    for drops in [[False, True, False], mask]:
        drops = torch.tensor(drops)
        expected = original.condition_image_feature(original.encode_image(image), drops)
        actual = routed.encode_conditioned_image(image, drops)
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-10)
        for feature, optimizer in zip((expected, actual), optimizers):
            optimizer.zero_grad(set_to_none=True)
            feature.square().mean().backward()
        for p, q in zip(original.parameters(), routed.parameters()):
            assert (p.grad is None) == (q.grad is None)
            if p.grad is not None:
                torch.testing.assert_close(p.grad, q.grad, atol=1e-12, rtol=1e-9)
        for optimizer in optimizers:
            optimizer.step()
        for p, q in zip(original.parameters(), routed.parameters()):
            torch.testing.assert_close(p, q, atol=1e-10, rtol=1e-8)


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("mask", [[False, False, False], [True, True, True], [False, True, False]])
def test_routed_rrdb_only_runs_required_inputs(shared, mask):
    _, _, model = small_model(shared)
    calls = {"image": [], "uncond": []}
    model.image_encoder.register_forward_pre_hook(lambda _, args: calls["image"].append(args[0].shape[0]))
    model.uncond_image_projection.register_forward_pre_hook(lambda _, args: calls["uncond"].append(args[0].shape[0]))
    model.encode_conditioned_image(torch.randn(3, 3, 8, 8), torch.tensor(mask))
    if shared:
        assert calls == {"image": [3], "uncond": []}
    else:
        n = mask.count(False)
        assert calls == {"image": [n] if n else [], "uncond": [1] if any(mask) else []}


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("dropped", [False, True])
def test_routed_rrdb_bf16(shared, dropped):
    _, _, model = small_model(shared)
    image = torch.randn(2, 3, 8, 8)
    mask = torch.full((2,), dropped)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        expected = model.condition_image_feature(model.encode_image(image), mask)
        actual = model.encode_conditioned_image(image, mask)
    assert actual.dtype == expected.dtype == torch.bfloat16
    torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.02)


class RoutedEndpointLoss(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image, state, mask):
        feature = self.model.encode_conditioned_image(image, mask)
        time = image.new_zeros(image.shape[0])
        return self.model.forward_logits_with_image_feat(state, feature, time, time).square().mean()


def routed_ddp_worker(rank, rendezvous):
    import os
    import torch.distributed as dist

    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    try:
        for shared in [False, True]:
            _, _, model = small_model(shared)
            ddp = torch.nn.parallel.DistributedDataParallel(RoutedEndpointLoss(model), find_unused_parameters=False)
            optimizer = torch.optim.AdamW(ddp.parameters())
            for step in range(3):
                mask = torch.full((2,), bool((rank + step) % 2))
                optimizer.zero_grad(set_to_none=True)
                loss = ddp(torch.randn(2, 3, 8, 8), torch.randn(2, model.num_classes, 8, 8), mask)
                loss.backward()
                assert all(p.grad is not None for p in ddp.parameters())
                optimizer.step()
            dist.barrier()
    finally:
        dist.destroy_process_group()


def test_routed_rrdb_two_rank_ddp(tmp_path):
    torch.multiprocessing.spawn(routed_ddp_worker, args=(str(tmp_path / "routed-gloo"),), nprocs=2)

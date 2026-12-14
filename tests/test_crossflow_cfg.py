from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import discrete_flow_maps
import losses
import training_objectives
from checkpoint import (
    _normalized_model_signature,
    checkpoint_payload,
    model_signature,
    validate_cfg_checkpoint,
)
from config import load_config
from model_factory import build_models
from training_objectives import (
    DDPCompatibleTrainingModel,
    crossflow_exchange_targets,
)


CROSSFLOW_CONFIG = (
    ROOT / "configs/cityscapes/original/psd/"
    "joint_crossflow_cfg_256x512_800ep.yaml"
)
STANDARD_CONFIG = (
    ROOT / "configs/cityscapes/original/_base_/"
    "cityscapes_256x512_800ep_cfg_no_align.yaml"
)


class CrossFlowTinySource(nn.Module):
    def __init__(self, classes: int):
        super().__init__()
        self.mean = nn.Conv2d(3, classes, 1, bias=False)
        self.fixed_std = 1.0
        self._source_checkpoint_loaded = False
        self.last_x0 = None

    def forward_statistics(self, image):
        mean = self.mean(image)
        return mean, torch.zeros_like(mean)

    def forward(self, image):
        mean, logvar = self.forward_statistics(image)
        x0 = mean + torch.randn_like(mean)
        self.last_x0 = x0
        return x0, mean, logvar


class CrossFlowTinyEndpoint(nn.Module):
    endpoint_type = "unet"
    cfg_enabled = True

    def __init__(self, classes: int, size: tuple[int, int]):
        super().__init__()
        self.num_classes = classes
        self.image_encoder = nn.Conv2d(3, 4, 1)
        self.mask_encoder = nn.Conv2d(classes, 4, 1)
        self.classifier = nn.Conv2d(4, classes, 1)
        self.pos_UNet = nn.Parameter(torch.zeros(4, *size))
        self.uncond_image_projection = nn.Identity()
        self.seen_features: list[torch.Tensor] = []

    def encode_image(self, image):
        return self.image_encoder(image)

    def expected_image_feature_size(self, image):
        return tuple(image.shape[-2:])

    def unconditional_image_feature(self, batch_size, spatial_size, *, dtype, device):
        feature = self.pos_UNet.unsqueeze(0)
        assert feature.shape[-2:] == spatial_size
        return feature.to(device=device, dtype=dtype).expand(batch_size, -1, -1, -1)

    def condition_image_feature(self, image_feat, condition_drop_mask):
        unconditional = self.unconditional_image_feature(
            image_feat.shape[0], tuple(image_feat.shape[-2:]),
            dtype=image_feat.dtype, device=image_feat.device,
        )
        self._last_condition_drop_mask = condition_drop_mask.detach().clone()
        return torch.where(
            condition_drop_mask[:, None, None, None], unconditional, image_feat
        )

    def forward_logits_with_image_feat(self, x, image_feat, s, t):
        del s, t
        self.seen_features.append(image_feat.detach().clone())
        return self.classifier(self.mask_encoder(x) + image_feat)

    def forward_logits(self, x, image, s, t):
        return self.forward_logits_with_image_feat(x, self.encode_image(image), s, t)


def crossflow_setup(batch_size: int = 3, dropout: float = 1.0):
    config = load_config(CROSSFLOW_CONFIG)
    classes = 4
    config["dataset"]["num_classes"] = classes
    config["dataset"]["image_size"] = [4, 4]
    config["model"]["num_classes"] = classes
    config["model"]["fusion_channels"] = 4
    config["cfg"]["dropout_prob"] = dropout
    config["cfg"]["uncond_image"]["channels"] = 4
    config["cfg"]["uncond_image"]["projection"]["type"] = "identity"
    config["source"]["supervision"]["active_epochs"]["start"] = 0
    config["loss"]["consistency"]["start"] = {"unit": "epoch", "value": 0}
    config["loss"]["consistency"]["warmup_epochs"] = 0
    endpoint = CrossFlowTinyEndpoint(classes, (4, 4))
    source = CrossFlowTinySource(classes)
    adapter = DDPCompatibleTrainingModel(endpoint, source, config)
    image = torch.randn(batch_size, 3, 4, 4)
    target = torch.stack([
        torch.full((4, 4), index % classes, dtype=torch.long)
        for index in range(batch_size)
    ])
    spatial = torch.stack([
        torch.full((4, 4), bool(index % 2 == 0), dtype=torch.bool)
        for index in range(batch_size)
    ])
    return config, adapter, endpoint, source, image, target, spatial


def test_cfg_method_defaults_and_crossflow_config():
    standard = load_config(STANDARD_CONFIG)
    crossflow = load_config(CROSSFLOW_CONFIG)
    assert standard["cfg"]["method"] == "standard"
    assert crossflow["cfg"]["method"] == "crossflow"
    assert crossflow["cfg"]["uncond_source"]["enabled"] is False
    assert crossflow["source"]["detach_from_flow"] is False
    assert crossflow["source"]["supervision"]["type"] == "align"
    assert crossflow["source"]["supervision"]["weight"] == 0.10
    assert crossflow["source"]["supervision"]["active_epochs"] == {"start": 399, "end": 800}
    assert crossflow["loss"]["consistency"]["type"] == "psd"
    assert crossflow["loss"]["consistency"]["enabled"] is True


def test_cfg_method_validation_and_cfg_disabled_compatibility():
    with pytest.raises(ValueError, match="cfg.method"):
        load_config(STANDARD_CONFIG, ["cfg.method=unknown"])
    disabled = load_config(
        STANDARD_CONFIG,
        ["cfg.enabled=false", "evaluation.cfg.enabled=false"],
    )
    assert disabled["cfg"]["enabled"] is False


def test_crossflow_exchange_is_selective_and_rolls_spatial_mask():
    target = torch.arange(3)[:, None, None].expand(3, 2, 2)
    spatial = torch.tensor([True, False, True])[:, None, None].expand_as(target)
    drop = torch.tensor([True, False, True])
    exchanged, exchanged_spatial = crossflow_exchange_targets(
        target, drop, spatial
    )
    assert torch.equal(exchanged[:, 0, 0], torch.tensor([1, 1, 0]))
    assert torch.equal(
        exchanged_spatial[:, 0, 0], torch.tensor([False, False, True])
    )
    assert all(
        not torch.equal(exchanged[index], target[index])
        for index in (0, 2)
    )


def test_crossflow_batch_size_one_disables_unconditional_branch():
    _, adapter, endpoint, source, image, target, spatial = crossflow_setup(
        batch_size=1, dropout=1.0
    )
    result = adapter(
        operation="stage1_objectives", image=image, target=target,
        spatial_valid_mask=spatial, epoch_index=0, progress_in_epoch=0.0,
    )
    result["loss"].backward()
    assert adapter._last_condition_drop_mask.tolist() == [False]
    assert torch.equal(adapter._last_cfg_target_original, adapter._last_cfg_target_flow)
    assert endpoint.pos_UNet.grad is not None
    assert source.mean.weight.grad is not None


def test_crossflow_source_is_image_conditioned_for_both_branches():
    config, _, _, source, image, _, _ = crossflow_setup()
    false_mask = torch.zeros(image.shape[0], dtype=torch.bool)
    true_mask = torch.ones(image.shape[0], dtype=torch.bool)
    torch.manual_seed(123)
    conditional, _ = discrete_flow_maps.sample_prior(
        config, image, None, source,
        sampling_mode="training", condition_drop_mask=false_mask,
    )
    torch.manual_seed(123)
    unconditional, _ = discrete_flow_maps.sample_prior(
        config, image, None, source,
        sampling_mode="training", condition_drop_mask=true_mask,
    )
    assert torch.equal(conditional, unconditional)
    assert not hasattr(source, "pos_source")


def test_production_crossflow_models_omit_pos_source():
    config = load_config(CROSSFLOW_CONFIG)
    config["dataset"]["image_size"] = [8, 8]
    config["source"].update({
        "backbone": "unet", "pretrained": False, "decoder_channels": 8,
    })
    config["model"]["fusion_channels"] = 8
    config["model"]["rrdb_blocks"] = 1
    config["model"]["rrdb_growth_channels"] = 4
    config["model"]["unet"].update({
        "base_channels": 8,
        "channel_mults": [1],
        "num_res_blocks": 1,
        "attention_levels": [],
        "num_heads": 1,
        "time_embedding_dim": 16,
    })
    config["cfg"]["uncond_image"]["channels"] = 3
    endpoint, source = build_models(config, torch.device("cpu"))
    assert not hasattr(source, "pos_source")
    assert endpoint.pos_UNet.shape == (3, 8, 8)


def test_crossflow_unconditional_ce_backpropagates_to_image_source():
    config, adapter, _, source, image, target, spatial = crossflow_setup(
        dropout=1.0
    )
    config["source"]["use_loss_align"] = False
    config["source"]["supervision"] = {"type": "none", "weight": 0.0}
    result = adapter(
        operation="stage1_objectives", image=image, target=target,
        spatial_valid_mask=spatial, epoch_index=0, progress_in_epoch=0.0,
    )
    assert result["source_objective"].item() == 0.0
    result["loss"].backward()
    assert source.mean.weight.grad is not None
    assert source.mean.weight.grad.abs().sum().item() > 0.0


def test_crossflow_ce_path_psd_and_alignment_use_the_intended_targets(monkeypatch):
    config, adapter, endpoint, source, image, target, spatial = crossflow_setup(
        dropout=0.5
    )
    real_rand = torch.rand
    rand_calls = 0

    def controlled_rand(*args, **kwargs):
        nonlocal rand_calls
        rand_calls += 1
        if rand_calls == 1:
            return torch.tensor([0.1, 0.9, 0.2], device=kwargs.get("device"))
        return real_rand(*args, **kwargs)

    captured: dict[str, object] = {"path_targets": []}
    real_linear_path = training_objectives.linear_path
    real_ce = losses.diagonal_cross_entropy

    def capture_path(x0, x1, time, cfg, difficulty=None):
        captured["path_targets"].append(x1.detach().clone())
        return real_linear_path(x0, x1, time, cfg, difficulty)

    def capture_ce(logits, labels, *args, **kwargs):
        captured["ce_target"] = labels.detach().clone()
        return real_ce(logits, labels, *args, **kwargs)

    def capture_alignment(mu, labels, **kwargs):
        captured["align_target"] = labels.detach().clone()
        # Differentiable, finite alignment surrogate for this routing test.
        return mu[:, 0].square() + labels.to(mu).mul(0.0)

    monkeypatch.setattr(torch, "rand", controlled_rand)
    monkeypatch.setattr(training_objectives, "linear_path", capture_path)
    monkeypatch.setattr(losses, "diagonal_cross_entropy", capture_ce)
    monkeypatch.setattr(
        discrete_flow_maps, "source_alignment_map_from_indices", capture_alignment
    )
    result = adapter(
        operation="joint_objectives", image=image, target=target,
        spatial_valid_mask=spatial, epoch_index=0, progress_in_epoch=1.0,
    )
    result["loss"].backward()

    expected = target.clone()
    expected[[0, 2]] = target[[1, 0]]
    expected_x1 = torch.nn.functional.one_hot(
        expected, num_classes=config["dataset"]["num_classes"]
    ).permute(0, 3, 1, 2).float()
    assert torch.equal(adapter._last_cfg_target_original, target)
    assert torch.equal(adapter._last_cfg_target_flow, expected)
    assert torch.equal(captured["ce_target"], expected)
    assert torch.equal(captured["align_target"], target)
    assert len(captured["path_targets"]) == 2  # PSD path and diagonal path
    assert all(torch.equal(value, expected_x1) for value in captured["path_targets"])
    assert len(endpoint.seen_features) == 4  # diagonal + PSD teacher/student
    assert all(
        torch.equal(endpoint.seen_features[0], feature)
        for feature in endpoint.seen_features[1:]
    )
    assert source.mean.weight.grad is not None
    assert torch.isfinite(source.mean.weight.grad).all()
    assert endpoint.pos_UNet.grad is not None


def test_crossflow_bf16_forward_backward_and_no_pos_source():
    _, adapter, endpoint, source, image, target, spatial = crossflow_setup(
        dropout=1.0
    )
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        result = adapter(
            operation="stage1_objectives", image=image, target=target,
            spatial_valid_mask=spatial, epoch_index=0, progress_in_epoch=0.0,
        )
    result["loss"].backward()
    assert not hasattr(source, "pos_source")
    for parameter in (source.mean.weight, endpoint.pos_UNet):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_crossflow_checkpoint_round_trip_and_method_mismatch():
    config, adapter, endpoint, source, image, target, spatial = crossflow_setup()
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=1.0e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    result = adapter(
        operation="stage1_objectives", image=image, target=target,
        spatial_valid_mask=spatial, epoch_index=0, progress_in_epoch=0.0,
    )
    result["loss"].backward()
    optimizer.step()
    payload = checkpoint_payload(
        config=config, epoch=1, global_step=1,
        model=endpoint, source_model=source,
        optimizer=optimizer, scheduler=scheduler, scaler=None, metrics={},
    )
    assert "pos_UNet" in payload["model"]
    assert "pos_source" not in payload["source_model"]
    assert payload["model_signature"]["cfg"]["method"] == "crossflow"
    validate_cfg_checkpoint(payload, config, "crossflow.pt")

    _, restored, restored_endpoint, restored_source, *_ = crossflow_setup()
    restored_endpoint.load_state_dict(payload["model"], strict=True)
    restored_source.load_state_dict(payload["source_model"], strict=True)
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1.0e-3)
    restored_optimizer.load_state_dict(payload["optimizer"])
    assert torch.equal(restored_endpoint.pos_UNet, endpoint.pos_UNet)

    standard = dict(config)
    standard["cfg"] = dict(config["cfg"], method="standard")
    with pytest.raises(RuntimeError, match="CFG method mismatch"):
        validate_cfg_checkpoint(payload, standard, "crossflow.pt")


def test_standard_signature_records_the_cfg_method():
    standard = load_config(STANDARD_CONFIG)
    current = model_signature(standard)
    legacy = model_signature(standard)
    legacy["cfg"].pop("method")
    assert current["cfg"]["method"] == "standard"
    assert _normalized_model_signature(legacy) == current


def _crossflow_ddp_worker(rank: int, world_size: int, rendezvous: str):
    os.environ.update({
        "GLOO_SOCKET_IFNAME": "lo",
        "RANK": str(rank),
        "LOCAL_RANK": str(rank),
        "WORLD_SIZE": str(world_size),
    })
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}",
        rank=rank, world_size=world_size,
    )
    try:
        _, adapter, endpoint, source, image, target, spatial = crossflow_setup(
            dropout=float(rank)
        )
        ddp = nn.parallel.DistributedDataParallel(
            adapter, find_unused_parameters=False
        )
        result = ddp(
            operation="stage1_objectives", image=image, target=target,
            spatial_valid_mask=spatial, epoch_index=0, progress_in_epoch=0.0,
        )
        result["loss"].backward()
        assert not hasattr(source, "pos_source")
        assert source.mean.weight.grad is not None
        assert endpoint.pos_UNet.grad is not None
        assert torch.isfinite(endpoint.pos_UNet.grad).all()
    finally:
        dist.destroy_process_group()


def test_crossflow_two_rank_ddp_has_no_unused_parameters(tmp_path):
    mp.spawn(
        _crossflow_ddp_worker,
        args=(2, str(tmp_path / "crossflow-gloo-rendezvous")),
        nprocs=2,
        join=True,
    )

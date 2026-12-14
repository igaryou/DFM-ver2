from copy import deepcopy
from pathlib import Path

import pytest
import torch
from torch import nn

from checkpoint import model_signature
from config import load_config
from discrete_flow_maps import sample_prior
from model import ImageEncoder
from model_factory import build_models
from source_model import LightweightSourceUNet, SegFormerSourceGenerator


CITYSCAPES = Path(__file__).resolve().parents[1] / "configs/cityscapes/original"
BASELINE = CITYSCAPES / "_base_/cityscapes_256x512_800ep_rrdb_ver2.yaml"
EXPERIMENTS = [
    ("source_segformer_b1_standard_decoder", ["source.segformer_decoder=standard"]),
    ("source_unet_base32", [
        "source.backbone=unet", "source.unet_variant=lightweight",
        "source.lightweight_unet.base_channels=32", "source.pretrained=false",
        "source.lightweight_unet.encoder_res_blocks=[1,1,1,1]",
        "source.lightweight_unet.decoder_res_blocks=[1,1,1]",
    ]),
    ("image_encoder_rrdb_c64_g32_b3", ["model.image_encoder.base_channels=64"]),
]


def recipe(index, overrides=()):
    return load_config(
        CITYSCAPES / f"ablation/cityscapes_256x512_{EXPERIMENTS[index][0]}.yaml",
        overrides,
    )


@pytest.mark.parametrize("index", range(3))
def test_ablation_preserves_baseline_recipe_except_its_target(index):
    baseline = load_config(BASELINE, EXPERIMENTS[index][1])
    actual = recipe(index)
    assert all(actual["checkpoint"][key] is None for key in ("resume", "init_from", "weights_from"))
    assert actual["source"]["checkpoint"] is None
    assert actual["training"]["train_endpoint"] and actual["training"]["epochs"] == 800
    assert not actual["source"]["freeze"] and not actual["source"]["detach_from_flow"]
    assert actual["source"]["supervision"]["weight"] == 0.1
    assert actual["source"]["supervision"]["active_epochs"] == {"start": 400, "end": 800}
    for key in ("experiment", "wandb"):
        assert actual[key]["name"] != baseline[key]["name"]
        if key == "experiment":
            assert actual[key]["output_dir"] != baseline[key]["output_dir"]
            assert actual[key]["stage"] == baseline[key]["stage"] == "joint_training"
        for field in ("name", "output_dir", "tags"):
            if field in actual[key]:
                baseline[key][field] = actual[key][field]
    baseline["runtime"]["config_path"] = actual["runtime"]["config_path"]
    assert actual == baseline
    original = load_config(BASELINE)
    assert model_signature(actual) != model_signature(original)


def test_standard_head_projects_all_four_stages_and_fuses_at_quarter_resolution():
    config = recipe(0, ["source.pretrained=false"])
    _, source = build_models(config, torch.device("cpu"))
    assert isinstance(source, SegFormerSourceGenerator)
    head = source.decode_head
    assert [(layer.proj.in_features, layer.proj.out_features)
            for layer in head.linear_projections] == [(64, 256), (128, 256), (320, 256), (512, 256)]
    inputs = []
    hook = head.linear_fuse.register_forward_pre_hook(
        lambda _module, args: inputs.append(tuple(args[0].shape))
    )
    try:
        source.eval()
        with torch.inference_mode():
            x0, _ = sample_prior(
                config, torch.rand(1, 3, 256, 512), None, source, sampling_mode="inference",
            )
    finally:
        hook.remove()
    assert inputs == [(1, 1024, 64, 128)]
    assert x0.shape == (1, 20, 256, 512)


def test_lightweight_source_odd_size_and_alignment_gradient():
    config = recipe(1)
    _, source = build_models(config, torch.device("cpu"))
    assert isinstance(source.network, LightweightSourceUNet)
    assert len(source.network.down_blocks) == 4
    assert len(source.network.up_blocks) == 3
    assert [block.branch[2].out_channels for block in source.network.down_blocks] == [32, 64, 128, 256]
    assert not any(
        "attention" in type(layer).__name__.lower() or "embedding" in type(layer).__name__.lower()
        for layer in source.modules()
    )
    image = torch.rand(1, 3, 33, 65)
    target = torch.randint(0, 19, (1, 33, 65))
    one_hot = nn.functional.one_hot(target, num_classes=20).permute(0, 3, 1, 2).float()
    x0, stats = sample_prior(
        config, image, one_hot, source, target_full=target,
        valid_mask_full=torch.ones_like(target, dtype=torch.bool),
        epoch_index=400, sampling_mode="training",
    )
    assert x0.shape == (1, 20, 33, 65)
    loss = stats["weighted_source_supervision"]
    assert loss.isfinite() and loss.item() > 0
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in source.parameters())


def test_lightweight_source_topology_overrides_and_legacy_signature():
    from source_model import build_source_model

    old = recipe(1)
    del old["source"]["lightweight_unet"]
    old["source"]["decoder_channels"] = 32
    current = recipe(1)
    assert model_signature(old) == model_signature(current)
    build_source_model(current).load_state_dict(build_source_model(old).state_dict(), strict=True)

    changed = recipe(1, [
        "source.lightweight_unet.base_channels=16",
        "source.lightweight_unet.channel_mults=[1,2,4]",
        "source.lightweight_unet.encoder_res_blocks=[0,2,1]",
        "source.lightweight_unet.decoder_res_blocks=2",
    ])
    source = build_source_model(changed)
    net = source.network
    assert net.input.out_channels == 16
    assert [len(net.down_blocks[0]), len(net.down_blocks[1])] == [0, 2]
    assert net.down_blocks[2].branch[2].out_channels == 64
    assert [len(stage) for stage in net.up_blocks] == [2, 2]
    with torch.inference_mode():
        mu, _ = source.forward_statistics(torch.zeros(1, 3, 31, 47))
    assert mu.shape == (1, 20, 31, 47)
    assert model_signature(changed) != model_signature(current)
    with pytest.raises(ValueError, match="decoder_res_blocks"):
        recipe(1, ["source.lightweight_unet.decoder_res_blocks=[1,1]"])


def test_rrdb_width_projection_and_legacy_parameter_layout():
    config = recipe(2, ["source.pretrained=false"])
    model, source = build_models(config, torch.device("cpu"))
    assert source.segformer_decoder == "custom"
    encoder = model.image_encoder
    assert len(encoder.body) == 3
    for rrdb in encoder.body:
        assert len(rrdb.blocks) == 3
        for block in rrdb.blocks:
            assert [(layer.in_channels, layer.out_channels) for layer in block.layers] == [
                (64, 32), (96, 32), (128, 32), (160, 32),
            ]
            assert (block.final.in_channels, block.final.out_channels) == (192, 64)
    assert (encoder.output_projection.in_channels, encoder.output_projection.out_channels) == (64, 128)
    with torch.inference_mode():
        image = torch.rand(1, 3, 32, 32)
        assert model.encode_image(image).shape == (1, 128, 32, 32)
        logits = model.forward_logits(torch.rand(1, 20, 32, 32), image, torch.zeros(1), torch.ones(1))
        assert logits.shape == (1, 20, 32, 32)

    legacy_config = deepcopy(config)
    legacy_config["model"]["image_encoder"]["base_channels"] = None
    from model import build_image_encoder
    legacy = build_image_encoder(legacy_config["model"])
    state = ImageEncoder(128, 3, 32, downsample_factor=1).state_dict()
    legacy.load_state_dict(state, strict=True)
    assert legacy.output_projection is None
    assert "image_encoder" not in model_signature(legacy_config)["model"]


def test_attention_source_reuses_dfm_unet_without_time_conditioning():
    from model import AttentionBlock, DFMUNet
    from source_model import build_source_model

    path = CITYSCAPES / "ablation/cityscapes_256x512_source_dfm_unet_base32_attention.yaml"
    config = load_config(path)
    previous = recipe(1)
    assert config["model"] == previous["model"]
    assert config["experiment"]["output_dir"] != previous["experiment"]["output_dir"]
    assert model_signature(config) != model_signature(previous)
    source = build_source_model(config)
    net = source.network
    assert isinstance(net, DFMUNet)
    assert net.embed_s is None and net.embed_delta is None
    assert not any(".time." in key for key in net.state_dict())
    expected_attention = {id(net.down_blocks[-1][0].attention),
                          id(net.middle[0].attention), id(net.up_blocks[0][0].attention)}
    assert {id(m) for m in net.modules() if isinstance(m, AttentionBlock)} == expected_attention
    assert 9_000_000 < sum(p.numel() for p in source.parameters()) < 11_000_000
    mu, logvar = source.forward_statistics(torch.randn(1, 3, 31, 47))
    assert mu.shape == logvar.shape == (1, 20, 31, 47)
    mu.square().mean().backward()
    assert net.middle[0].attention.qkv.weight.grad is not None

    altered = load_config(path, ["source.dfm_unet.attention_levels=[3,4]"])
    assert model_signature(altered) != model_signature(config)
    with pytest.raises(ValueError, match="attention_levels"):
        load_config(path, ["source.dfm_unet.attention_levels=[5]"])

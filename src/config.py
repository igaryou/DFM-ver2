from __future__ import annotations

import copy
import math
import os
from pathlib import Path
from typing import Any, Iterable

import yaml


DEFAULT_CONFIG: dict[str, Any] = {
    "experiment": {
        "name": "",
        "seed": 42,
        "output_dir": "",
        "stage": "diagonal_pretrain",
    },
    "runtime": {
        "device": "auto",
        "amp": True,
        "amp_dtype": "bf16",
        "compile": False,
        "deterministic": False,
        "debug_first_batch_shapes": False,
        "config_path": None,
    },
    "distributed": {
        "enabled": "auto",
        "backend": "nccl",
        "init_method": "env://",
        "find_unused_parameters": False,
        "broadcast_buffers": False,
        "gradient_as_bucket_view": True,
    },
    "dataset": {
        "name": "cityscapes",
        "protocol": "mmseg",
        "root": "",
        "pickle_path": None,
        "split_path": None,
        "cache_dir": None,
        "num_classes": 20,
        "in_channels": 3,
        "eval_num_classes": 19,
        "void_class_index": 19,
        "background_index": None,
        "ignore_index": 19,
        "reduce_zero_label": False,
        "train_split": "train",
        "val_split": "val",
        "image_size": [256, 512],
        "crop_size": None,
        "num_workers": 8,
        "pin_memory": True,
        "persistent_workers": False,
        "fixed_resize": {
            "enabled": False,
            "image_interpolation": "bilinear",
            "mask_interpolation": "nearest",
            "antialias": True,
        },
    },
    "augmentation": {
        "enabled": True,
        "horizontal_flip": {"enabled": True, "probability": 0.5},
        "vertical_flip": {"enabled": False, "probability": 0.5},
        "random_rotation_90": {"enabled": False},
        "color_jitter": {
            "enabled": True,
            "brightness": 0.2,
            "contrast": 0.2,
            "saturation": 0.2,
            "hue": 0.1,
        },
        "imagenet_normalize": False,
        "random_resize": {
            "enabled": False,
            "base_scale": {"width": 2048, "height": 512},
            "ratio_range": [0.5, 2.0],
            "keep_ratio": True,
        },
        "random_crop": {
            "enabled": False,
            "size": [512, 512],
            "cat_max_ratio": 0.75,
            "ignore_index": 0,
            "max_attempts": 10,
        },
        "photometric_distortion": {
            "enabled": False,
            "brightness_delta": 32.0,
            "contrast_range": [0.5, 1.5],
            "saturation_range": [0.5, 1.5],
            "hue_delta": 18.0,
        },
        "normalize": {
            "enabled": False,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "pad": {
            "enabled": False,
            "size": [512, 512],
            "image_value": 0.0,
            "mask_value": 0,
        },
    },
    "model": {
        "backbone": "unet",
        "num_classes": 20,
        "state_downsample_factor": 4,
        "fusion_channels": 128,
        "image_encoder": {
            "type": "rrdb",
            "base_channels": None,
            "variant": "tiny",
            "pretrained": False,
            "freeze": False,
            "input_already_normalized": False,
            "neck": {
                "type": "none",
                "channels": 256,
            },
        },
        "rrdb_blocks": 5,
        "rrdb_growth_channels": 32,
        "endpoint": {
            "type": "unet",
            "segformer_variant": "b2",
            "pretrained": False,
            "image_encoder": {
                "type": "rrdb",
                "channels": 64,
                "blocks": 3,
                "growth_channels": 32,
            },
            "state_encoder": {
                "channels": 64,
                "blocks": 2,
            },
            "fusion": {
                "type": "concat",
                "channels": 128,
            },
            "decoder_channels": 256,
            "time_embedding_dim": 256,
        },
        "unet": {
            "base_channels": 64,
            "channel_mults": [1, 2, 4, 4],
            "num_res_blocks": 2,
            "attention_levels": [3],
            "num_heads": 4,
            "dropout": 0.0,
            "time_embedding_dim": 256,
        },
    },
    "source": {
        "type": "trainable_segformer",
        "prior_type": "image_gaussian",
        "prior_noise_std": 1.0,
        "backbone": "segformer",
        "segformer_variant": "b0",
        "segformer_decoder": "custom",
        "unet_variant": "legacy",
        "dfm_unet": {
            "base_channels": 32,
            "channel_mults": [1, 2, 4, 4, 8],
            "num_res_blocks": 1,
            "attention_levels": [4],
            "num_heads": 4,
            "dropout": 0.0,
        },
        "lightweight_unet": {
            "base_channels": None,
            "channel_mults": [1, 2, 4, 8],
            "encoder_res_blocks": 1,
            "decoder_res_blocks": 1,
        },
        "pretrained": True,
        "checkpoint": None,
        "freeze": False,
        "detach_from_flow": False,
        "freeze_encoder": False,
        "decoder_channels": 128,
        "learned_logvar": False,
        "fixed_std": None,
        "variance_mode": "channelwise",
        "logvar_model": {
            "mode": "shared",
            "backbone": "segformer",
            "segformer_variant": "b0",
            "segformer_decoder": "custom",
            "pretrained": True,
            "freeze_encoder": False,
            "decoder_channels": 128,
            "input_already_normalized": False,
        },
        "variance_regularization": {
            "enabled": False,
            "target_std": 1.0,
            "weight": 0.0,
            "init_at_target": False,
        },
        "mu_tanh_scale": 0.0,
        "use_loss_align": True,
        "align_weight": 0.15,
        "var_weight": 0.0,
        "align_eps": 1.0e-8,
        "input_already_normalized": False,
        "model_id": None,
        "representation": "probability",
        "void_channel_value": 0.0,
        "supervision": {
            "type": None,
            "weight": None,
            "include_void": False,
            "active_epochs": {
                "start": 0,
                "end": None,
            },
            "weight_schedule": {
                "type": "fixed",
                "initial": None,
                "final": None,
                "steps": None,
                "unit": "optimizer_step",
                "start": 0,
                "start_epoch": None,
                "duration": None,
            },
        },
        "diagnostics": {
            "enabled": False,
            "visualization": False,
            "max_visualizations": 16,
            "entropy_bins": 10,
        },
        "simplex_prior": {
            "training": {
                "lambda": 0.8,
                "temperature": 1.0,
                "dirichlet_alpha": 1.0,
            },
            "inference": {
                "lambda": 0.8,
                "temperature": 1.0,
                "dirichlet_alpha": 1.0,
            },
        },
        "bounded_gaussian": {
            "amplitude": 1.0,
            "temperature": 1.0,
            "variance": {
                "type": "fixed",
                "rho": 0.0,
                "normalization": "rank",
                "eps": 1.0e-8,
            },
        },
    },
    "cfg": {
        "enabled": False,
        "method": "standard",
        "dropout_prob": 0.1,
        # Backward-compatible shorthand accepted by early CFG experiment files.
        "uncond_image_channels": None,
        "uncond_source": {
            "enabled": True,
            "init": "zeros",
        },
        "uncond_image": {
            "enabled": True,
            "channels": 64,
            "init": "zeros",
            "init_std": 0.02,
            "share_image_encoder": False,
            "projection": {"type": "conv1x1"},
        },
    },
    "flow": {
        "time_eps": 1.0e-5,
        "probability_eps": 1.0e-8,
        "start_time": 0.0,
        "target_smoothing": {
            "enabled": False,
            "p": 0.0,
        },
        "path": {
            "type": "power",
            "exponent": 1.0,
            "entropy": {
                "normalization": "rank",
                "eps": 1.0e-8,
                "image_wise": True,
                "zscore_clip": 3.0,
                "exclude_ignore": True,
                "exclude_predicted_void": False,
            },
            "scheduler": {
                "type": "mean_preserving_additive",
                "beta": 0.5,
                "difficulty_gamma": 1.0,
            },
            "diagnostics": {
                "enabled": True,
                "visualization": False,
                "times": [0.2, 0.4, 0.6, 0.8],
            },
        },
    },
    "time_sampling": {
        "distribution": "uniform_sorted",
        "min_time": 0.0,
        "max_time": 1.0,
        "min_gap": 1.0e-5,
    },
    "training": {
        "train_endpoint": True,
        "schedule_unit": "auto",
        "epochs": 150,
        "max_iterations": None,
        "max_optimizer_steps": None,
        "max_batches_per_epoch": None,
        "batch_size": 4,
        "grad_accum_steps": 1,
        "optimizer": {
            "name": "adamw",
            "lr": 5.0e-5,
            "weight_decay": 1.0e-4,
            "betas": [0.9, 0.999],
            "parameter_groups": {
                "model": {"lr": None},
                "source": {"lr": None},
            },
        },
        "scheduler": {
            "name": "cosine",
            "stage_aware": False,
            "warmup_epochs": 20,
            "warmup_start_factor": 0.1,
            "eta_min": 1.0e-6,
            "warmup_steps": 0,
            "power": 1.0,
            "min_lr": 0.0,
            "step_unit": "epoch",
        },
        "grad_clip": 1.0,
        "label_smoothing": 0.1,
        "log_interval": 50,
        "checkpoint_interval_epochs": 10,
        "checkpoint_interval_steps": None,
        "validation_epochs": [50, 100, 150],
        "stages": {
            "enabled": False,
            "source_pretrain": {
                "enabled": False, "start_epoch": 0, "end_epoch": 0,
                "train_source": True, "train_flow": False,
            },
            "flow_training": {
                "enabled": False, "start_epoch": 0, "end_epoch": 150,
                "train_source": True, "train_flow": True,
            },
        },
        "flow_weight_schedule": {
            "type": "fixed", "unit": "epoch", "start_epoch": 0,
            "duration": None, "initial": 1.0, "final": 1.0,
        },
    },
    "loss": {
        "ignore_index": None,
        "mask_pixel_losses": False,
        "primary": {
            "type": "diagonal_ce",
            "weight": 1.0,
            "adaptive_weighting": {"enabled": False, "r": 0.5, "c": 0.01},
        },
        "consistency": {
            "enabled": False,
            "type": "esd",
            "weight": 0.0,
            "start_epoch": 0,
            "start": {"unit": "epoch", "value": 0},
            "warmup_epochs": 0,
            "warmup_steps": 0,
            "schedule": "linear",
            "max_weight": 1.0,
            "precision": {
                "jvp_dtype": "bf16",
                "numerical_dtype": "fp32",
                "debug_assertions": False,
            },
            "psd": {"loss_resolution": "state", "ignore_void": True},
            "gradient_surgery": {
                "enabled": False,
                "priority": "diagonal",
                "scope": "endpoint_model",
                "eps": 1.0e-12,
            },
            "learnable_weight": {
                "enabled": False,
                "dependency": "s",
                "type": "uncertainty",
                "time_embedding_dim": 32,
                "hidden_dim": 64,
                "init_effective_weight": 0.5,
                "lr": None,
                "weight_decay": 0.0,
            },
            "csd": {},
            "ecld": {
                "ec_weight": 4.0,
                "td_weight": 2.0,
                "time_weighting": "none",
            },
            "esd": {
                "formulation": "stabilized_logit_space",
                "source": "discrete_flow_maps",
                "additional_numerical_safeguards": True,
            },
            "adaptive_kl": {
                "enabled": False,
                "c": 1.0e-6,
                "r": 0.5,
                "normalize_mean": True,
                "max_weight": 100.0,
            },
            "invalid_teacher": {
                "strategy": "mask_pixel",
                "log_eps": 1.0e-6,
                "skip_batch_threshold": None,
            },
        },
    },
    "checkpoint": {
        "save_only_validation_epochs": False,
        "selection": {"metric": "mIoU", "mode": "max", "after_epoch": 0},
        "resume": None,
        "init_from": None,
        "weights_from": None,
        "init_source_only": False,
        "load_optimizer": True,
        "load_scheduler": True,
        "strict_model": True,
    },
    "evaluation": {
        "source_only": False,
        "split": "val",
        "batch_size": 4,
        "num_steps": 15,
        "num_samples": 1,
        "stochastic_num_samples": [],
        "aggregation": "probability_mean",
        "sampler": "flow_map",
        "save_predictions": True,
        "max_visualizations": 16,
        "max_batches": None,
        "random_subset_size": None,
        "random_subset_seed": 42,
        "checkpoint": None,
        "resize": {"width": 2048, "height": 512, "keep_ratio": True},
        "size_divisor": None,
        "original_resolution": False,
        "interpolation": "bilinear",
        "align_corners": False,
        "eval_class_indices": None,
        "ignore_index": None,
        "nanmean": False,
        "exclude_void_from_prediction": True,
        "interval": {"unit": "epoch", "value": None},
        "test_time_augmentation": {"enabled": False, "flip": False},
        "cfg": {"enabled": False, "guidance_scale": 1.0},
    },
    "wandb": {
        "enabled": True,
        "project": "DFM",
        "name": None,
        "entity": None,
        "mode": "online",
        "tags": [],
    },
}

# These sections were added after the original YAML format. Let older configs
# inherit their disabled/safe defaults instead of breaking compatibility.
REQUIRED_SECTIONS = tuple(
    section for section in DEFAULT_CONFIG if section not in {"distributed", "cfg"}
)
REQUIRED_KEYS = (
    "experiment.name",
    "experiment.output_dir",
    "experiment.stage",
    "dataset.root",
    "dataset.num_classes",
    "model.num_classes",
    "training.epochs",
    "loss.primary.type",
)


def _expand(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand(item) for item in value]
    if isinstance(value, str):
        return os.path.expandvars(os.path.expanduser(value))
    return value


def _merge(defaults: dict[str, Any], supplied: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(defaults)
    for key, value in supplied.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _check_unknown(supplied: dict[str, Any], schema: dict[str, Any], prefix: str = "") -> None:
    for key, value in supplied.items():
        dotted = f"{prefix}.{key}" if prefix else key
        if key not in schema:
            raise ValueError(f"Unknown config key: {dotted}")
        if isinstance(value, dict):
            if not isinstance(schema[key], dict):
                raise ValueError(f"Config key must not be a mapping: {dotted}")
            _check_unknown(value, schema[key], dotted)


def select(config: dict[str, Any], dotted_key: str, default: Any = None) -> Any:
    value: Any = config
    for part in dotted_key.split("."):
        if not isinstance(value, dict) or part not in value:
            return default
        value = value[part]
    return value


def _validate_required(raw: dict[str, Any]) -> None:
    for section in REQUIRED_SECTIONS:
        if section not in raw:
            raise ValueError(f"Missing required config section: {section}")
    for dotted in REQUIRED_KEYS:
        if select(raw, dotted, None) in (None, ""):
            raise ValueError(f"Missing required config key: {dotted}")


def lightweight_unet_settings(source: dict) -> dict:
    """Resolve source U-Net widths and per-stage block counts."""
    defaults = DEFAULT_CONFIG["source"]["lightweight_unet"]
    options = {**defaults, **source.get("lightweight_unet", {})}
    base = options["base_channels"]
    if base is None:
        base = source["decoder_channels"]
    if type(base) is not int or base < 1:
        raise ValueError("source lightweight U-Net base width must be a positive integer")
    mults = options["channel_mults"]
    if not isinstance(mults, list) or len(mults) < 2 or any(
        type(mult) is not int or mult < 1 for mult in mults
    ):
        raise ValueError("source.lightweight_unet.channel_mults requires at least two positive integers")

    def counts(key, stages):
        values = options[key]
        if type(values) is int:
            values = [values] * stages
        if not isinstance(values, list) or len(values) != stages or any(
            type(count) is not int or count < 0 for count in values
        ):
            raise ValueError(
                f"source.lightweight_unet.{key} requires a nonnegative integer "
                f"or a list of {stages} nonnegative integers"
            )
        return list(values)

    return dict(
        base_channels=base, channel_mults=list(mults),
        encoder_res_blocks=counts("encoder_res_blocks", len(mults)),
        decoder_res_blocks=counts("decoder_res_blocks", len(mults) - 1),
    )


def source_dfm_unet_settings(source: dict) -> dict:
    options = {**DEFAULT_CONFIG["source"]["dfm_unet"], **source.get("dfm_unet", {})}
    for key in ("base_channels", "num_res_blocks", "num_heads"):
        if type(options[key]) is not int or options[key] < 1:
            raise ValueError(f"source.dfm_unet.{key} must be a positive integer")
    mults = options["channel_mults"]
    if not isinstance(mults, list) or len(mults) < 2 or any(
        type(mult) is not int or mult < 1 for mult in mults
    ):
        raise ValueError("source.dfm_unet.channel_mults requires at least two positive integers")
    levels = options["attention_levels"]
    if not isinstance(levels, list) or any(
        type(level) is not int or not 0 <= level < len(mults) for level in levels
    ) or len(levels) != len(set(levels)):
        raise ValueError("source.dfm_unet.attention_levels must contain unique stage indices")
    if any(options["base_channels"] * mults[level] % options["num_heads"] for level in levels):
        raise ValueError("source.dfm_unet attention stage widths must be divisible by num_heads")
    dropout = options["dropout"]
    if type(dropout) not in (int, float) or not 0 <= dropout < 1:
        raise ValueError("source.dfm_unet.dropout must be in [0, 1)")
    return {**options, "channel_mults": list(mults), "attention_levels": sorted(levels)}


def validate_config(config: dict[str, Any]) -> dict[str, Any]:
    stage = select(config, "experiment.stage")
    valid_stages = {
        "diagonal_pretrain",
        "consistency_distillation",
        "esd_distillation",
        "joint_training",
    }
    if stage not in valid_stages:
        raise ValueError(f"experiment.stage must be one of {sorted(valid_stages)}")
    dataset = config["dataset"]
    if dataset["name"] not in {"cityscapes", "ade20k", "lidc"}:
        raise ValueError("dataset.name must be cityscapes, ade20k, or lidc")
    if dataset["protocol"] not in {"mmseg", "original", "lidc"}:
        raise ValueError("dataset.protocol must be mmseg, original, or lidc")
    if dataset["name"] == "lidc":
        if dataset["protocol"] != "lidc":
            raise ValueError("LIDC requires dataset.protocol=lidc")
    elif dataset["protocol"] == "lidc":
        raise ValueError("dataset.protocol=lidc is LIDC-only")
    elif dataset["name"] != "cityscapes" and dataset["protocol"] != "mmseg":
        raise ValueError("dataset.protocol=original is currently Cityscapes-only")
    if dataset["in_channels"] not in {1, 3}:
        raise ValueError("dataset.in_channels must be 1 or 3")
    if dataset["num_classes"] != config["model"]["num_classes"]:
        raise ValueError("dataset.num_classes and model.num_classes must match")
    cfg = config["cfg"]
    if not isinstance(cfg["enabled"], bool):
        raise ValueError("cfg.enabled must be a boolean")
    cfg_method = cfg["method"]
    if cfg_method not in {"standard", "crossflow"}:
        raise ValueError("cfg.method must be standard or crossflow")
    dropout_prob = cfg["dropout_prob"]
    if (
        isinstance(dropout_prob, bool)
        or not isinstance(dropout_prob, (int, float))
        or not math.isfinite(dropout_prob)
        or not 0.0 <= dropout_prob <= 1.0
    ):
        raise ValueError("cfg.dropout_prob must be in [0,1]")
    for block_name in ("uncond_source", "uncond_image"):
        block = cfg[block_name]
        if not isinstance(block["enabled"], bool):
            raise ValueError(f"cfg.{block_name}.enabled must be a boolean")
        supported_init = {"zeros", "normal"} if block_name == "uncond_image" else {"zeros"}
        if block["init"] not in supported_init:
            raise ValueError(f"cfg.{block_name}.init must be one of {sorted(supported_init)}")
    init_std = cfg["uncond_image"]["init_std"]
    if (
        isinstance(init_std, bool) or not isinstance(init_std, (int, float))
        or not math.isfinite(init_std) or init_std <= 0
    ):
        raise ValueError("cfg.uncond_image.init_std must be finite and positive")
    shorthand_channels = cfg.get("uncond_image_channels")
    if shorthand_channels is not None:
        if (
            isinstance(shorthand_channels, bool)
            or not isinstance(shorthand_channels, int)
            or shorthand_channels <= 0
        ):
            raise ValueError("cfg.uncond_image_channels must be null or a positive integer")
        cfg["uncond_image"]["channels"] = shorthand_channels
    uncond_channels = cfg["uncond_image"]["channels"]
    if (
        isinstance(uncond_channels, bool)
        or not isinstance(uncond_channels, int)
        or uncond_channels <= 0
    ):
        raise ValueError("cfg.uncond_image.channels must be a positive integer")
    projection_type = cfg["uncond_image"]["projection"]["type"]
    if projection_type not in {"conv1x1", "identity", "rrdb"}:
        raise ValueError(
            "cfg.uncond_image.projection.type must be conv1x1, identity or rrdb"
        )
    share_encoder = cfg["uncond_image"]["share_image_encoder"]
    if not isinstance(share_encoder, bool):
        raise ValueError("cfg.uncond_image.share_image_encoder must be boolean")
    if share_encoder and projection_type != "rrdb":
        raise ValueError("share_image_encoder requires cfg.uncond_image.projection.type=rrdb")
    if projection_type == "rrdb":
        if uncond_channels != config["dataset"]["in_channels"]:
            raise ValueError("CFG RRDB embedding channels must match dataset.in_channels")
        if config["model"]["image_encoder"]["type"] != "rrdb":
            raise ValueError("CFG RRDB projection requires model.image_encoder.type=rrdb")
    if (
        projection_type == "identity"
        and uncond_channels != config["model"]["fusion_channels"]
    ):
        raise ValueError(
            "CFG identity projection requires "
            "cfg.uncond_image.channels == model.fusion_channels"
        )
    if cfg["enabled"]:
        if config["source"]["prior_type"] != "image_gaussian":
            raise ValueError("CFG training requires source.prior_type=image_gaussian")
        if config["source"]["learned_logvar"] is not False:
            raise ValueError("CFG training requires source.learned_logvar=false")
        fixed_std = config["source"]["fixed_std"]
        if (
            isinstance(fixed_std, bool)
            or not isinstance(fixed_std, (int, float))
            or fixed_std <= 0
        ):
            raise ValueError("CFG training requires source.fixed_std > 0")
        if config["source"]["freeze"]:
            raise ValueError("CFG training requires source.freeze=false")
        supervision = config["source"].get("supervision") or {}
        if cfg_method == "standard":
            if config["source"].get("use_loss_align", False):
                raise ValueError(
                    "standard CFG training requires source.use_loss_align=false"
                )
            if supervision.get("type") not in {None, "none"} or float(
                supervision.get("weight") or 0.0
            ) != 0.0:
                raise ValueError(
                    "standard CFG training requires "
                    "source.supervision.type=none and weight=0"
                )
            if not cfg["uncond_source"]["enabled"]:
                raise ValueError(
                    "standard CFG training requires the unconditional source branch"
                )
        elif supervision.get("type") not in {None, "none", "align"}:
            raise ValueError(
                "crossflow CFG source.supervision.type must be none or align"
            )
        if (
            cfg_method == "crossflow"
            and config["source"].get("detach_from_flow", False)
        ):
            raise ValueError(
                "crossflow CFG requires source.detach_from_flow=false"
            )
        if not cfg["uncond_image"]["enabled"]:
            raise ValueError(
                "CFG training requires the unconditional image branch"
            )
        if config["model"].get("endpoint", {}).get("type", "unet") != "unet":
            raise ValueError("CFG currently supports model.endpoint.type=unet")
    evaluation_cfg = config["evaluation"]["cfg"]
    if not isinstance(evaluation_cfg["enabled"], bool):
        raise ValueError("evaluation.cfg.enabled must be a boolean")
    guidance_scale = evaluation_cfg["guidance_scale"]
    if (
        isinstance(guidance_scale, bool)
        or not isinstance(guidance_scale, (int, float))
        or not math.isfinite(guidance_scale)
        or guidance_scale < 0
    ):
        raise ValueError("evaluation.cfg.guidance_scale must be non-negative")
    if evaluation_cfg["enabled"] and not cfg["enabled"]:
        raise ValueError(
            "evaluation CFG requires a CFG-trained model (cfg.enabled=true)"
        )
    exclude_void = config["evaluation"]["exclude_void_from_prediction"]
    if not isinstance(exclude_void, bool):
        raise ValueError("evaluation.exclude_void_from_prediction must be a boolean")
    void_class_index = dataset["void_class_index"]
    if exclude_void and (
        isinstance(void_class_index, bool)
        or not isinstance(void_class_index, int)
        or not 0 <= void_class_index < dataset["num_classes"]
    ):
        raise ValueError(
            "dataset.void_class_index must be a valid class index when "
            "evaluation.exclude_void_from_prediction=true"
        )
    if dataset["name"] == "cityscapes":
        if dataset["num_classes"] != 20:
            raise ValueError("DFM Cityscapes training requires exactly 20 classes")
        if dataset["eval_num_classes"] != 19 or dataset["void_class_index"] != 19:
            raise ValueError("Cityscapes requires 19 eval classes and void index 19")
        augmentation = config["augmentation"]
        if (
            augmentation["random_crop"]["enabled"]
            and augmentation["random_crop"]["ignore_index"] != 19
        ):
            raise ValueError(
                "Cityscapes random_crop.ignore_index must be void index 19"
            )
        if (
            augmentation["pad"]["enabled"]
            and augmentation["pad"]["mask_value"] != 19
        ):
            raise ValueError("Cityscapes pad.mask_value must be void index 19")
        if (
            augmentation["normalize"]["enabled"]
            and augmentation["imagenet_normalize"]
        ):
            raise ValueError(
                "Cityscapes normalize and legacy imagenet_normalize must not both be enabled"
            )
        if (
            augmentation["normalize"]["enabled"]
            and config["source"]["backbone"] == "segformer"
            and not config["source"]["input_already_normalized"]
        ):
            raise ValueError(
                "Normalized Cityscapes input requires "
                "source.input_already_normalized=true for SegFormer"
            )
    elif dataset["name"] == "ade20k":
        if dataset["num_classes"] != 151 or dataset["eval_num_classes"] != 150:
            raise ValueError("ADE20K 151-state protocol requires 151 model and 150 eval classes")
        if dataset["background_index"] != 0 or dataset["ignore_index"] != 0:
            raise ValueError("ADE20K requires background_index=ignore_index=0")
        if dataset["reduce_zero_label"] is not False:
            raise ValueError("ADE20K 151-state protocol requires reduce_zero_label=false")
        if config["loss"]["ignore_index"] != 0 or not config["loss"]["mask_pixel_losses"]:
            raise ValueError("ADE20K requires loss.ignore_index=0 and mask_pixel_losses=true")
        if dataset["void_class_index"] != 0:
            raise ValueError("ADE20K dataset.void_class_index must be 0")
        if config["source"]["input_already_normalized"] != config["augmentation"]["normalize"]["enabled"]:
            raise ValueError(
                "ADE20K source.input_already_normalized must match dataset normalization"
            )
        if config["evaluation"]["eval_class_indices"] != [1, 150]:
            raise ValueError("ADE20K evaluation.eval_class_indices must be [1, 150]")
        if config["evaluation"]["ignore_index"] != 0:
            raise ValueError("ADE20K evaluation.ignore_index must be 0")
        evaluation = config["evaluation"]
        if not evaluation["original_resolution"]:
            raise ValueError("ADE20K requires original_resolution evaluation")
        if evaluation["interpolation"] != "bilinear" or evaluation["align_corners"]:
            raise ValueError("ADE20K evaluation requires bilinear and align_corners=false")
        if evaluation["test_time_augmentation"]["enabled"]:
            raise ValueError("ADE20K main protocol requires TTA disabled")
        crop = config["augmentation"]["random_crop"]
        if crop["ignore_index"] != 0:
            raise ValueError("ADE20K random_crop.ignore_index must be 0")
        if config["augmentation"]["pad"]["mask_value"] != 0:
            raise ValueError("ADE20K padding mask value must be 0")
    else:
        if dataset["protocol"] != "lidc":
            raise ValueError("LIDC requires dataset.protocol=lidc")
        if dataset["num_classes"] != 2 or dataset["eval_num_classes"] != 2:
            raise ValueError("LIDC requires exactly two model/evaluation classes")
        if dataset["in_channels"] != 1:
            raise ValueError("LIDC requires dataset.in_channels=1")
        if config["model"]["state_downsample_factor"] != 1:
            raise ValueError("LIDC requires model.state_downsample_factor=1")
        if not dataset["pickle_path"] or not dataset["split_path"] or not dataset["cache_dir"]:
            raise ValueError("LIDC requires dataset.pickle_path, split_path, and cache_dir")
        if dataset["train_split"] != "train" or dataset["val_split"] != "val":
            raise ValueError("LIDC uses the fixed train/val/test split names")
        if dataset["void_class_index"] != -1 or dataset["ignore_index"] is not None:
            raise ValueError("LIDC has no void/ignore class")
        if config["loss"]["ignore_index"] is not None:
            raise ValueError("LIDC loss.ignore_index must be null")
        if config["evaluation"]["eval_class_indices"] != [0, 1]:
            raise ValueError("LIDC evaluation.eval_class_indices must be [0, 1]")
        if config["evaluation"]["exclude_void_from_prediction"]:
            raise ValueError("LIDC must not exclude a prediction class as void")
        if config["source"]["backbone"] not in {"unet", "segformer"}:
            raise ValueError("LIDC source.backbone must be unet or segformer")
        if config["source"]["backbone"] == "segformer" and config["source"]["pretrained"]:
            raise ValueError("LIDC 1-channel SegFormer source requires pretrained=false")
        if config["model"]["image_encoder"]["type"] != "rrdb":
            raise ValueError("LIDC currently uses the 1-channel-capable RRDB image encoder")
    fixed_resize = dataset["fixed_resize"]
    if fixed_resize["image_interpolation"] != "bilinear":
        raise ValueError("dataset.fixed_resize.image_interpolation must be bilinear")
    if fixed_resize["mask_interpolation"] != "nearest":
        raise ValueError("dataset.fixed_resize.mask_interpolation must be nearest")
    if not isinstance(fixed_resize["antialias"], bool):
        raise ValueError("dataset.fixed_resize.antialias must be boolean")
    if dataset["protocol"] == "original":
        if fixed_resize["enabled"] is not True:
            raise ValueError("original protocol requires dataset.fixed_resize.enabled=true")
        if config["evaluation"]["original_resolution"]:
            raise ValueError("original protocol evaluates directly at fixed resolution")
        augmentation = config["augmentation"]
        for name in ("random_resize", "random_crop", "photometric_distortion", "pad"):
            if augmentation[name]["enabled"]:
                raise ValueError(f"original protocol requires augmentation.{name}.enabled=false")
    if len(config["dataset"]["image_size"]) != 2:
        raise ValueError("dataset.image_size must be [height, width]")
    if config["dataset"]["crop_size"] is not None and len(config["dataset"]["crop_size"]) != 2:
        raise ValueError("dataset.crop_size must be null or [height, width]")
    if config["runtime"]["amp_dtype"] not in {"bf16", "fp16"}:
        raise ValueError("runtime.amp_dtype must be bf16 or fp16")
    if not isinstance(config["runtime"]["debug_first_batch_shapes"], bool):
        raise ValueError("runtime.debug_first_batch_shapes must be a boolean")
    training = config["training"]
    if training["schedule_unit"] not in {"auto", "epoch", "step", "optimizer_step"}:
        raise ValueError("training.schedule_unit must be auto, epoch, step, or optimizer_step")
    if dataset["protocol"] == "original" and training["schedule_unit"] != "epoch":
        raise ValueError("original protocol requires training.schedule_unit=epoch")
    if (
        isinstance(training["grad_accum_steps"], bool)
        or not isinstance(training["grad_accum_steps"], int)
        or training["grad_accum_steps"] <= 0
    ):
        raise ValueError("training.grad_accum_steps must be a positive integer")
    if (
        training["max_batches_per_epoch"] is not None
        and training["max_batches_per_epoch"] <= 0
    ):
        raise ValueError("training.max_batches_per_epoch must be null or positive")
    if training["max_optimizer_steps"] is not None and training["max_optimizer_steps"] <= 0:
        raise ValueError("training.max_optimizer_steps must be null or positive")
    checkpoint_interval_steps = training["checkpoint_interval_steps"]
    if checkpoint_interval_steps is not None and (
        isinstance(checkpoint_interval_steps, bool)
        or not isinstance(checkpoint_interval_steps, int)
        or checkpoint_interval_steps <= 0
    ):
        raise ValueError(
            "training.checkpoint_interval_steps must be null or a positive integer"
        )
    stages = training["stages"]
    if not isinstance(stages["enabled"], bool):
        raise ValueError("training.stages.enabled must be boolean")
    if stages["enabled"]:
        intervals = []
        for stage_name in ("source_pretrain", "flow_training"):
            stage_config = stages[stage_name]
            for flag in ("enabled", "train_source", "train_flow"):
                if not isinstance(stage_config[flag], bool):
                    raise ValueError(f"training.stages.{stage_name}.{flag} must be boolean")
            if not stage_config["enabled"]:
                continue
            start_epoch, end_epoch = stage_config["start_epoch"], stage_config["end_epoch"]
            if (isinstance(start_epoch, bool) or isinstance(end_epoch, bool)
                    or not isinstance(start_epoch, int) or not isinstance(end_epoch, int)
                    or not 0 <= start_epoch < end_epoch <= training["epochs"]):
                raise ValueError(f"training.stages.{stage_name} has an invalid epoch interval")
            intervals.append((start_epoch, end_epoch, stage_name))
        intervals.sort()
        if not intervals or intervals[0][0] != 0 or intervals[-1][1] != training["epochs"]:
            raise ValueError("enabled training stages must cover epochs [0, training.epochs)")
        if any(left[1] != right[0] for left, right in zip(intervals, intervals[1:])):
            raise ValueError("enabled training stages must be contiguous and non-overlapping")
        if config["source"]["freeze"] and any(
            stages[name]["enabled"] and stages[name]["train_source"]
            for name in ("source_pretrain", "flow_training")
        ):
            raise ValueError("source.freeze=true conflicts with a stage train_source=true")
    flow_schedule = training["flow_weight_schedule"]
    if flow_schedule["type"] not in {"fixed", "linear"}:
        raise ValueError("training.flow_weight_schedule.type must be fixed or linear")
    if flow_schedule["type"] == "linear":
        if flow_schedule["unit"] not in {"epoch", "step", "optimizer_step"}:
            raise ValueError("training.flow_weight_schedule.unit is invalid")
        if (flow_schedule["duration"] is None or isinstance(flow_schedule["duration"], bool)
                or not isinstance(flow_schedule["duration"], int) or flow_schedule["duration"] <= 0):
            raise ValueError("training.flow_weight_schedule.duration must be positive")
        if any(not isinstance(flow_schedule[key], (int, float)) for key in ("initial", "final")):
            raise ValueError("training.flow_weight_schedule endpoints must be numeric")
    scheduler = training["scheduler"]
    if not isinstance(scheduler["stage_aware"], bool):
        raise ValueError("training.scheduler.stage_aware must be boolean")
    if scheduler["stage_aware"]:
        if not stages["enabled"]:
            raise ValueError("stage-aware scheduler requires training.stages.enabled=true")
        if scheduler["step_unit"] != "epoch":
            raise ValueError("stage-aware scheduler currently requires step_unit=epoch")
        if scheduler["name"] not in {"constant", "cosine"}:
            raise ValueError("stage-aware scheduler supports constant or cosine")
    if scheduler["step_unit"] not in {"epoch", "optimizer_step"}:
        raise ValueError("training.scheduler.step_unit must be epoch or optimizer_step")
    if scheduler["name"] not in {"constant", "cosine", "poly"}:
        raise ValueError("training.scheduler.name must be constant, cosine, or poly")
    if scheduler["name"] == "poly":
        if scheduler["step_unit"] != "optimizer_step":
            raise ValueError("poly scheduler requires step_unit=optimizer_step")
        if training["max_optimizer_steps"] is None:
            raise ValueError("poly scheduler requires training.max_optimizer_steps")
        if scheduler["warmup_steps"] < 0 or scheduler["power"] <= 0:
            raise ValueError("poly warmup_steps must be non-negative and power positive")
    if scheduler["name"] == "cosine" and scheduler["step_unit"] == "optimizer_step":
        maximum = training["max_optimizer_steps"]
        if maximum is None:
            raise ValueError(
                "optimizer-step cosine scheduler requires training.max_optimizer_steps"
            )
        if scheduler["warmup_steps"] < 0 or scheduler["warmup_steps"] >= maximum:
            raise ValueError(
                "optimizer-step cosine warmup_steps must satisfy "
                "0 <= warmup_steps < max_optimizer_steps"
            )
    if not (0.0 < scheduler["warmup_start_factor"] <= 1.0):
        raise ValueError(
            "training.scheduler.warmup_start_factor must satisfy 0 < factor <= 1"
        )
    evaluation = config["evaluation"]
    if isinstance(evaluation["num_steps"], bool) or not isinstance(evaluation["num_steps"], int) or evaluation["num_steps"] <= 0:
        raise ValueError("evaluation.num_steps must be a positive integer")
    if isinstance(evaluation["num_samples"], bool) or not isinstance(evaluation["num_samples"], int) or evaluation["num_samples"] <= 0:
        raise ValueError("evaluation.num_samples must be a positive integer")
    stochastic_counts = evaluation["stochastic_num_samples"]
    if not isinstance(stochastic_counts, list) or any(
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
        for value in stochastic_counts
    ):
        raise ValueError(
            "evaluation.stochastic_num_samples must be a list of positive integers"
        )
    if stochastic_counts != sorted(set(stochastic_counts)):
        raise ValueError(
            "evaluation.stochastic_num_samples must be sorted and contain no duplicates"
        )
    if stochastic_counts and dataset["protocol"] != "lidc":
        raise ValueError("stochastic_num_samples is currently supported only for LIDC")
    if evaluation["aggregation"] not in {"probability_mean", "majority_vote"}:
        raise ValueError("evaluation.aggregation must be probability_mean or majority_vote")
    evaluation_interval = config["evaluation"]["interval"]
    if evaluation_interval["unit"] not in {"epoch", "optimizer_step"}:
        raise ValueError("evaluation.interval.unit must be epoch or optimizer_step")
    interval_value = evaluation_interval["value"]
    if interval_value is not None and (
        isinstance(interval_value, bool)
        or not isinstance(interval_value, int)
        or interval_value <= 0
    ):
        raise ValueError("evaluation.interval.value must be null or a positive integer")
    distributed = config["distributed"]
    if distributed["enabled"] not in {"auto", True, False}:
        raise ValueError("distributed.enabled must be auto, true, or false")
    if distributed["backend"] not in {"nccl", "gloo"}:
        raise ValueError("distributed.backend must be nccl or gloo")
    if distributed["init_method"] != "env://":
        raise ValueError("distributed.init_method currently supports only env://")
    if config["model"]["backbone"] != "unet":
        raise ValueError("This DFM implementation currently supports model.backbone=unet")
    endpoint = config["model"]["endpoint"]
    if endpoint["type"] not in {"unet", "segformer"}:
        raise ValueError("model.endpoint.type must be unet or segformer")
    if endpoint["segformer_variant"] not in {f"b{i}" for i in range(6)}:
        raise ValueError(
            "model.endpoint.segformer_variant must be b0, b1, b2, b3, b4, or b5"
        )
    if not isinstance(endpoint["pretrained"], bool):
        raise ValueError("model.endpoint.pretrained must be a boolean")
    if endpoint["type"] == "segformer" and endpoint["pretrained"]:
        raise ValueError("fused-feature Endpoint SegFormer requires pretrained=false")
    endpoint_image = endpoint["image_encoder"]
    if endpoint_image["type"] != "rrdb":
        raise ValueError("model.endpoint.image_encoder.type must be rrdb")
    for dotted, value in (
        ("image_encoder.channels", endpoint_image["channels"]),
        ("image_encoder.blocks", endpoint_image["blocks"]),
        ("image_encoder.growth_channels", endpoint_image["growth_channels"]),
        ("state_encoder.channels", endpoint["state_encoder"]["channels"]),
        ("state_encoder.blocks", endpoint["state_encoder"]["blocks"]),
        ("fusion.channels", endpoint["fusion"]["channels"]),
        ("decoder_channels", endpoint["decoder_channels"]),
        ("time_embedding_dim", endpoint["time_embedding_dim"]),
    ):
        minimum = 0 if dotted.endswith("blocks") else 1
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            qualifier = "non-negative" if minimum == 0 else "positive"
            raise ValueError(
                f"model.endpoint.{dotted} must be a {qualifier} integer"
            )
    if endpoint["fusion"]["type"] not in {"concat", "add"}:
        raise ValueError("model.endpoint.fusion.type must be concat or add")
    if (
        endpoint["type"] == "segformer"
        and endpoint["fusion"]["type"] == "add"
        and endpoint_image["channels"] != endpoint["state_encoder"]["channels"]
    ):
        raise ValueError("add fusion requires equal image/state encoder channels")
    image_encoder = config["model"]["image_encoder"]
    if image_encoder["type"] not in {"rrdb", "swin", "convnext"}:
        raise ValueError("model.image_encoder.type must be rrdb, swin, or convnext")
    rrdb_width = image_encoder["base_channels"]
    if rrdb_width is not None:
        if type(rrdb_width) is not int or rrdb_width < 1:
            raise ValueError("model.image_encoder.base_channels must be a positive integer or null")
        if image_encoder["type"] != "rrdb" or endpoint["type"] != "unet":
            raise ValueError("model.image_encoder.base_channels requires an RRDB image encoder and U-Net endpoint")
    if image_encoder["variant"] not in {"tiny", "small", "base", "large"}:
        raise ValueError(
            "model.image_encoder.variant must be tiny, small, base, or large"
        )
    if image_encoder["neck"]["type"] not in {"none", "ddp_fpn_merge"}:
        raise ValueError(
            "model.image_encoder.neck.type must be none or ddp_fpn_merge"
        )
    if (
        isinstance(image_encoder["neck"]["channels"], bool)
        or not isinstance(image_encoder["neck"]["channels"], int)
        or image_encoder["neck"]["channels"] <= 0
    ):
        raise ValueError("model.image_encoder.neck.channels must be a positive integer")
    if image_encoder["type"] == "rrdb" and image_encoder["pretrained"]:
        raise ValueError("RRDB does not provide pretrained weights")
    if image_encoder["type"] == "rrdb" and image_encoder["freeze"]:
        raise ValueError("RRDB has no separate pretrained backbone to freeze")
    if image_encoder["type"] in {"swin", "convnext"}:
        dataset_input_normalized = bool(
            config["augmentation"]["normalize"]["enabled"]
            or config["augmentation"]["imagenet_normalize"]
        )
        encoder_expects_normalized = image_encoder["input_already_normalized"]
        if dataset_input_normalized and not encoder_expects_normalized:
            raise ValueError(
                "Normalized dataset input requires "
                "model.image_encoder.input_already_normalized=true "
                "for swin/convnext"
            )
        if not dataset_input_normalized and encoder_expects_normalized:
            raise ValueError(
                "Unnormalized dataset input requires "
                "model.image_encoder.input_already_normalized=false "
                "for swin/convnext"
            )
    state_factor = config["model"]["state_downsample_factor"]
    if (
        isinstance(state_factor, bool)
        or not isinstance(state_factor, int)
        or state_factor < 1
        or state_factor & (state_factor - 1)
    ):
        raise ValueError("model.state_downsample_factor must be a positive power of two")
    if config["source"]["prior_type"] not in {
        "gaussian", "dirichlet", "image_gaussian", "image_bounded_gaussian",
        "image_simplex_mixture",
    }:
        raise ValueError(
            "source.prior_type must be gaussian, dirichlet, image_gaussian, "
            "image_bounded_gaussian, or image_simplex_mixture"
        )
    if config["source"]["prior_type"] == "image_bounded_gaussian":
        amplitude = config["source"]["bounded_gaussian"]["amplitude"]
        if (
            isinstance(amplitude, bool)
            or not isinstance(amplitude, (int, float))
            or amplitude <= 0
        ):
            raise ValueError(
                "source.bounded_gaussian.amplitude must be positive"
            )
        temperature = config["source"]["bounded_gaussian"]["temperature"]
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or temperature <= 0
        ):
            raise ValueError(
                "source.bounded_gaussian.temperature must be positive"
            )
        fixed_std = config["source"]["fixed_std"]
        if (
            isinstance(fixed_std, bool)
            or not isinstance(fixed_std, (int, float))
            or fixed_std <= 0
        ):
            raise ValueError(
                "image_bounded_gaussian requires source.fixed_std > 0"
            )
        if config["source"]["learned_logvar"] is not False:
            raise ValueError(
                "image_bounded_gaussian requires source.learned_logvar=false"
            )
        variance = config["source"]["bounded_gaussian"]["variance"]
        if variance["type"] not in {"fixed", "entropy_adaptive"}:
            raise ValueError(
                "source.bounded_gaussian.variance.type must be fixed or "
                "entropy_adaptive"
            )
        rho = variance["rho"]
        if (
            isinstance(rho, bool)
            or not isinstance(rho, (int, float))
            or not 0 <= rho < 1
        ):
            raise ValueError(
                "source.bounded_gaussian.variance.rho must satisfy 0 <= rho < 1"
            )
        if variance["normalization"] not in {
            "mean", "zscore", "minmax", "rank"
        }:
            raise ValueError(
                "source.bounded_gaussian.variance.normalization is invalid"
            )
        if (
            isinstance(variance["eps"], bool)
            or not isinstance(variance["eps"], (int, float))
            or variance["eps"] <= 0
        ):
            raise ValueError(
                "source.bounded_gaussian.variance.eps must be positive"
            )
    simplex_prior = config["source"]["simplex_prior"]
    for sampling_mode in ("training", "inference"):
        parameters = simplex_prior[sampling_mode]
        lambda_value = parameters["lambda"]
        if (
            isinstance(lambda_value, bool)
            or not isinstance(lambda_value, (int, float))
            or not 0 <= lambda_value <= 1
        ):
            raise ValueError(
                f"source.simplex_prior.{sampling_mode}.lambda must be in [0,1]"
            )
        for key in ("temperature", "dirichlet_alpha"):
            value = parameters[key]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or value <= 0
            ):
                raise ValueError(
                    f"source.simplex_prior.{sampling_mode}.{key} must be positive"
                )
    if (
        config["source"]["prior_type"] == "image_simplex_mixture"
        and config["source"]["var_weight"] != 0
    ):
        raise ValueError("image_simplex_mixture requires source.var_weight=0")
    if config["source"]["type"] not in {
        "trainable_segformer", "task_finetuned_segformer"
    }:
        raise ValueError(
            "source.type must be trainable_segformer or task_finetuned_segformer"
        )
    if config["source"]["backbone"] not in {"segformer", "unet"}:
        raise ValueError("source.backbone must be segformer or unet")
    source = config["source"]
    variant = source["unet_variant"]
    if variant not in {"legacy", "lightweight", "dfm_unet"}:
        raise ValueError("source.unet_variant must be legacy, lightweight, or dfm_unet")
    if variant != "legacy" and (
        source["backbone"] != "unet"
        or source["type"] != "trainable_segformer"
        or source["pretrained"]
        or source["freeze_encoder"]
        or source["logvar_model"]["mode"] != "shared"
    ):
        raise ValueError(
            f"source.unet_variant={variant} requires a trainable unet backbone with "
            "no pretrained weights or separate encoder freeze and a shared variance model"
        )
    if variant == "lightweight":
        lightweight_unet_settings(source)
    elif variant == "dfm_unet":
        source_dfm_unet_settings(source)
    if config["source"]["segformer_variant"] not in {f"b{i}" for i in range(6)}:
        raise ValueError(
            "source.segformer_variant must be b0, b1, b2, b3, b4, or b5"
        )
    if config["source"]["segformer_decoder"] not in {"custom", "standard"}:
        raise ValueError(
            "source.segformer_decoder must be custom or standard"
        )
    variance_mode = config["source"]["variance_mode"]
    if variance_mode not in {"channelwise", "pixel_shared"}:
        raise ValueError(
            "source.variance_mode must be channelwise or pixel_shared"
        )
    logvar_model = config["source"]["logvar_model"]
    if logvar_model["mode"] not in {"shared", "separate"}:
        raise ValueError("source.logvar_model.mode must be shared or separate")
    if logvar_model["backbone"] not in {"segformer", "unet"}:
        raise ValueError(
            "source.logvar_model.backbone must be segformer or unet"
        )
    if logvar_model["segformer_variant"] not in {f"b{i}" for i in range(6)}:
        raise ValueError(
            "source.logvar_model.segformer_variant must be b0, b1, b2, b3, b4, or b5"
        )
    if logvar_model["segformer_decoder"] not in {"custom", "standard"}:
        raise ValueError(
            "source.logvar_model.segformer_decoder must be custom or standard"
        )
    for flag in ("pretrained", "freeze_encoder", "input_already_normalized"):
        if not isinstance(logvar_model[flag], bool):
            raise ValueError(f"source.logvar_model.{flag} must be boolean")
    if (
        isinstance(logvar_model["decoder_channels"], bool)
        or not isinstance(logvar_model["decoder_channels"], int)
        or logvar_model["decoder_channels"] <= 0
    ):
        raise ValueError(
            "source.logvar_model.decoder_channels must be a positive integer"
        )
    if logvar_model["mode"] == "separate":
        if config["source"]["type"] != "trainable_segformer":
            raise ValueError(
                "source.logvar_model.mode=separate requires type=trainable_segformer"
            )
        if not config["source"]["learned_logvar"]:
            raise ValueError(
                "source.logvar_model.mode=separate requires learned_logvar=true"
            )
        if config["source"]["fixed_std"] is not None:
            raise ValueError(
                "source.logvar_model.mode=separate requires fixed_std=null"
            )
        if (
            dataset["in_channels"] != 3
            and logvar_model["backbone"] == "segformer"
            and logvar_model["pretrained"]
        ):
            raise ValueError(
                "pretrained logvar SegFormer requires a 3-channel input"
            )
    variance_regularization = config["source"]["variance_regularization"]
    for flag in ("enabled", "init_at_target"):
        if not isinstance(variance_regularization[flag], bool):
            raise ValueError(
                f"source.variance_regularization.{flag} must be boolean"
            )
    target_std = variance_regularization["target_std"]
    if (
        isinstance(target_std, bool)
        or not isinstance(target_std, (int, float))
        or not math.isfinite(target_std)
        or target_std <= 0
    ):
        raise ValueError(
            "source.variance_regularization.target_std must be positive"
        )
    variance_weight = variance_regularization["weight"]
    if (
        isinstance(variance_weight, bool)
        or not isinstance(variance_weight, (int, float))
        or not math.isfinite(variance_weight)
        or variance_weight < 0
    ):
        raise ValueError(
            "source.variance_regularization.weight must be non-negative"
        )
    if variance_mode == "pixel_shared":
        if (
            logvar_model["mode"] == "shared"
            and config["source"]["backbone"] != "segformer"
        ):
            raise ValueError(
                "shared source.variance_mode=pixel_shared requires backbone=segformer"
            )
        if not config["source"]["learned_logvar"]:
            raise ValueError(
                "source.variance_mode=pixel_shared requires learned_logvar=true"
            )
        if config["source"]["fixed_std"] is not None:
            raise ValueError(
                "source.variance_mode=pixel_shared requires fixed_std=null"
            )
    if variance_regularization["enabled"]:
        if not config["source"]["learned_logvar"]:
            raise ValueError(
                "variance regularization requires source.learned_logvar=true"
            )
        if config["source"]["fixed_std"] is not None:
            raise ValueError(
                "variance regularization requires source.fixed_std=null"
            )
    if config["source"]["representation"] not in {"probability", "logits"}:
        raise ValueError("source.representation must be probability or logits")
    supervision = config["source"]["supervision"]
    if supervision["type"] not in {None, "none", "align", "cross_entropy"}:
        raise ValueError(
            "source.supervision.type must be none, align, or cross_entropy"
        )
    if supervision["weight"] is not None and supervision["weight"] < 0:
        raise ValueError("source.supervision.weight must be non-negative")
    # load_config validates both before and after CLI overrides. Legacy fixed
    # schedules are removed below for resolved-config/checkpoint compatibility,
    # so the second validation restores their implicit fixed semantics.
    weight_schedule = supervision.get(
        "weight_schedule",
        {"type": "fixed", "initial": None, "final": None, "steps": None},
    )
    if weight_schedule["type"] not in {"fixed", "linear"}:
        raise ValueError(
            "source.supervision.weight_schedule.type must be fixed or linear"
        )
    if weight_schedule["type"] == "linear":
        for key in ("initial", "final"):
            value = weight_schedule[key]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or value < 0
            ):
                raise ValueError(
                    f"source.supervision.weight_schedule.{key} must be non-negative"
                )
        unit = weight_schedule.get("unit", "optimizer_step")
        if unit not in {"epoch", "step", "optimizer_step"}:
            raise ValueError(
                "source.supervision.weight_schedule.unit must be epoch or optimizer_step"
            )
        duration = weight_schedule.get("duration")
        if duration is None:
            duration = weight_schedule.get("steps")
        if (
            isinstance(duration, bool)
            or not isinstance(duration, int)
            or duration <= 0
        ):
            label = "duration" if unit == "epoch" else "steps"
            raise ValueError(
                f"source.supervision.weight_schedule.{label} must be a positive integer"
            )
        start_epoch = weight_schedule.get("start_epoch")
        start = start_epoch if start_epoch is not None else weight_schedule.get("start", 0)
        if isinstance(start, bool) or not isinstance(start, int) or start < 0:
            raise ValueError(
                "source.supervision.weight_schedule start must be non-negative"
            )
    if (
        weight_schedule["type"] == "linear"
        and weight_schedule.get("unit", "optimizer_step") == "optimizer_step"
        and weight_schedule.get("start", 0) == 0
        and weight_schedule.get("start_epoch") is None
        and weight_schedule.get("duration") is None
    ):
        # Preserve the resolved shape of the original steps-based schedule.
        for key in ("unit", "start", "start_epoch", "duration"):
            weight_schedule.pop(key, None)
    if not isinstance(supervision.get("include_void", False), bool):
        raise ValueError("source.supervision.include_void must be boolean")
    active_epochs = supervision.get("active_epochs", {"start": 0, "end": None})
    start_epoch = active_epochs["start"]
    end_epoch = active_epochs["end"]
    if (
        isinstance(start_epoch, bool)
        or not isinstance(start_epoch, int)
        or start_epoch < 0
    ):
        raise ValueError(
            "source.supervision.active_epochs.start must be a non-negative integer"
        )
    if (
        end_epoch is not None
        and (
            isinstance(end_epoch, bool)
            or not isinstance(end_epoch, int)
            or end_epoch <= start_epoch
        )
    ):
        raise ValueError(
            "source.supervision.active_epochs.end must be null or an integer "
            "greater than start"
        )
    source_diagnostics = config["source"]["diagnostics"]
    if not isinstance(source_diagnostics["enabled"], bool) or not isinstance(
        source_diagnostics["visualization"], bool
    ):
        raise ValueError("source diagnostic flags must be boolean")
    if source_diagnostics["max_visualizations"] < 0:
        raise ValueError("source.diagnostics.max_visualizations must be non-negative")
    if source_diagnostics["entropy_bins"] <= 0:
        raise ValueError("source.diagnostics.entropy_bins must be positive")
    if not isinstance(config["evaluation"]["source_only"], bool):
        raise ValueError("evaluation.source_only must be boolean")
    if config["source"]["type"] == "task_finetuned_segformer":
        if config["source"]["prior_type"] not in {
            "image_gaussian", "image_bounded_gaussian"
        }:
            raise ValueError(
                "task_finetuned_segformer requires an image Gaussian source prior"
            )
        if config["source"]["backbone"] != "segformer":
            raise ValueError(
                "task_finetuned_segformer requires source.backbone=segformer"
            )
        if not config["source"]["model_id"]:
            raise ValueError("task_finetuned_segformer requires source.model_id")
        if config["source"]["learned_logvar"]:
            raise ValueError(
                "task_finetuned_segformer does not support learned_logvar=true"
            )
    if weight_schedule["type"] == "fixed":
        # Preserve the exact legacy resolved supervision mapping and behavior.
        supervision.pop("weight_schedule", None)
    if supervision.get("include_void", False) is False:
        # Preserve the exact legacy resolved supervision mapping.
        supervision.pop("include_void", None)
    if active_epochs == {"start": 0, "end": None}:
        # Preserve legacy resolved configs while allowing an explicit bounded range.
        supervision.pop("active_epochs", None)
    if config["flow"]["time_eps"] <= 0:
        raise ValueError("flow.time_eps must be positive")
    target_smoothing = config["flow"]["target_smoothing"]
    if not isinstance(target_smoothing["enabled"], bool):
        raise ValueError("flow.target_smoothing.enabled must be a boolean")
    smoothing_p = target_smoothing["p"]
    if (
        isinstance(smoothing_p, bool)
        or not isinstance(smoothing_p, (int, float))
        or not 0.0 <= smoothing_p < 1.0
    ):
        raise ValueError("flow.target_smoothing.p must satisfy 0 <= p < 1")
    if not target_smoothing["enabled"] and float(smoothing_p) != 0.0:
        raise ValueError(
            "flow.target_smoothing.p must be 0 when target smoothing is disabled"
        )
    path = config["flow"]["path"]
    if path["type"] not in {"power", "linear", "entropy_adaptive"}:
        raise ValueError("flow.path.type must be power, linear, or entropy_adaptive")
    if path["type"] == "power" and (
        isinstance(path["exponent"], bool)
        or not isinstance(path["exponent"], (int, float))
        or path["exponent"] <= 0
    ):
        raise ValueError("flow.path.exponent must be positive")
    if path["type"] == "entropy_adaptive":
        entropy = path["entropy"]
        if entropy["normalization"] not in {"mean", "zscore", "minmax", "rank"}:
            raise ValueError("flow.path.entropy.normalization is invalid")
        if entropy["eps"] <= 0 or entropy["zscore_clip"] <= 0:
            raise ValueError("entropy eps and zscore_clip must be positive")
        if entropy["image_wise"] is not True:
            raise ValueError("entropy normalization currently requires image_wise=true")
        if not isinstance(entropy["exclude_ignore"], bool):
            raise ValueError("entropy exclude_ignore must be boolean")
        if not isinstance(entropy["exclude_predicted_void"], bool):
            raise ValueError("entropy exclude_predicted_void must be boolean")
        path_scheduler = path["scheduler"]
        scheduler_type = path_scheduler["type"]
        if scheduler_type not in {
            "mean_preserving_additive", "additive", "exponential"
        }:
            raise ValueError("unsupported flow.path.scheduler.type")
        beta = path_scheduler["beta"]
        beta_invalid = (
            isinstance(beta, bool)
            or not isinstance(beta, (int, float))
            or beta < 0
            or (scheduler_type != "exponential" and beta > 1)
        )
        if beta_invalid:
            constraint = ">= 0" if scheduler_type == "exponential" else "in [0,1]"
            raise ValueError(
                f"flow.path.scheduler.beta must be {constraint} for {scheduler_type}"
            )
        gamma = path_scheduler["difficulty_gamma"]
        if (
            isinstance(gamma, bool)
            or not isinstance(gamma, (int, float))
            or gamma <= 0
        ):
            raise ValueError(
                "flow.path.scheduler.difficulty_gamma must be positive"
            )
        diagnostics = path["diagnostics"]
        if not isinstance(diagnostics["enabled"], bool) or not isinstance(
            diagnostics["visualization"], bool
        ):
            raise ValueError("path diagnostic flags must be boolean")
        if any(not 0 <= value <= 1 for value in diagnostics["times"]):
            raise ValueError("path diagnostic times must be in [0,1]")
        if stage == "diagonal_pretrain" and config["source"]["freeze"]:
            raise ValueError("entropy-adaptive Stage 1 requires a trainable source")
        if config["source"]["prior_type"] not in {
            "image_gaussian", "image_bounded_gaussian", "image_simplex_mixture"
        }:
            raise ValueError(
                "entropy-adaptive path requires an image-conditioned source prior"
            )
    else:
        # Keep legacy resolved path mappings byte-for-byte shaped as before.
        path.pop("entropy", None)
        path.pop("scheduler", None)
        path.pop("diagnostics", None)
    ts = config["time_sampling"]
    if ts["distribution"] != "uniform_sorted":
        raise ValueError("time_sampling.distribution must be uniform_sorted")
    if not (0.0 <= ts["min_time"] < ts["max_time"] <= 1.0):
        raise ValueError("time range must satisfy 0 <= min_time < max_time <= 1")
    if not (0.0 < ts["min_gap"] <= ts["max_time"] - ts["min_time"]):
        raise ValueError("time_sampling.min_gap is outside the configured range")
    invalid = config["loss"]["consistency"]["invalid_teacher"]
    if invalid["strategy"] not in {"clamp", "mask_pixel", "skip_batch"}:
        raise ValueError("invalid_teacher.strategy must be clamp, mask_pixel, or skip_batch")
    selection = config["checkpoint"]["selection"]
    only_validation = config["checkpoint"]["save_only_validation_epochs"]
    if not isinstance(only_validation, bool):
        raise ValueError("checkpoint.save_only_validation_epochs must be boolean")
    if only_validation and config["training"]["stages"]["enabled"]:
        raise ValueError("save_only_validation_epochs is not supported with staged training")
    metric = selection["metric"]
    if metric != "mIoU":
        valid_metrics = {
            f"{prefix}{count}"
            for prefix in ("ged", "hm_iou")
            for count in config["evaluation"]["stochastic_num_samples"]
        }
        if config["dataset"]["protocol"] != "lidc" or metric not in valid_metrics:
            raise ValueError("checkpoint.selection.metric must be mIoU or an enabled LIDC gedN/hm_iouN metric")
    expected_mode = "min" if metric.startswith("ged") else "max"
    if selection["mode"] != expected_mode:
        raise ValueError(f"checkpoint.selection.mode must be {expected_mode!r} for {metric}")
    after_epoch = selection["after_epoch"]
    if isinstance(after_epoch, bool) or not isinstance(after_epoch, int) or after_epoch < 0:
        raise ValueError("checkpoint.selection.after_epoch must be a non-negative integer")
    if config["training"]["stages"]["enabled"] and selection != DEFAULT_CONFIG["checkpoint"]["selection"]:
        raise ValueError("Custom checkpoint selection is not supported with staged training")
    checkpoint_sources = {
        key: config["checkpoint"][key]
        for key in ("resume", "init_from", "weights_from")
        if config["checkpoint"][key]
    }
    if len(checkpoint_sources) > 1:
        raise ValueError(
            "checkpoint.resume, checkpoint.init_from, and "
            "checkpoint.weights_from are mutually exclusive"
        )
    init_source_only = config["checkpoint"]["init_source_only"]
    if not isinstance(init_source_only, bool):
        raise ValueError("checkpoint.init_source_only must be boolean")
    if init_source_only and not config["checkpoint"]["init_from"]:
        raise ValueError("checkpoint.init_source_only requires checkpoint.init_from")
    consistency = config["loss"]["consistency"]
    adaptive_diagonal = config["loss"]["primary"]["adaptive_weighting"]
    if not isinstance(adaptive_diagonal["enabled"], bool):
        raise ValueError("loss.primary.adaptive_weighting.enabled must be boolean")
    if adaptive_diagonal["r"] < 0 or adaptive_diagonal["c"] <= 0:
        raise ValueError("adaptive diagonal weighting requires r >= 0 and c > 0")
    surgery = consistency["gradient_surgery"]
    if surgery["priority"] != "diagonal" or surgery["scope"] != "endpoint_model":
        raise ValueError("gradient surgery supports diagonal/endpoint_model only")
    if surgery["eps"] <= 0:
        raise ValueError("gradient surgery eps must be positive")
    learnable = consistency["learnable_weight"]
    if learnable["type"] != "uncertainty":
        raise ValueError("learnable consistency weighting supports uncertainty only")
    if learnable["time_embedding_dim"] <= 0 or learnable["hidden_dim"] <= 0:
        raise ValueError("learnable consistency weight dimensions must be positive")
    if learnable["init_effective_weight"] <= 0:
        raise ValueError("learnable consistency initial effective weight must be positive")
    if surgery["enabled"] and consistency["type"] != "psd":
        raise ValueError("gradient surgery is supported only for PSD")
    if learnable["enabled"]:
        expected_dependency = {"psd": "s", "esd": "st"}.get(consistency["type"])
        if expected_dependency is None:
            raise ValueError("learnable weighting is supported only for PSD and ESD")
        if learnable["dependency"] != expected_dependency:
            raise ValueError(
                f"{consistency['type'].upper()} learnable weighting requires "
                f"dependency={expected_dependency}"
            )
    start = consistency["start"]
    if start["unit"] not in {"epoch", "optimizer_step"}:
        raise ValueError("loss.consistency.start.unit must be epoch or optimizer_step")
    if start["value"] < 0:
        raise ValueError("loss.consistency.start.value must be non-negative")
    if consistency["warmup_epochs"] < 0:
        raise ValueError("loss.consistency.warmup_epochs must be non-negative")
    if consistency["warmup_steps"] < 0:
        raise ValueError("loss.consistency.warmup_steps must be non-negative")
    if consistency["type"] not in {"psd", "csd", "ecld", "esd"}:
        raise ValueError("loss.consistency.type must be psd, csd, ecld, or esd")
    if consistency["schedule"] != "linear":
        raise ValueError("loss.consistency.schedule currently supports only linear")
    precision = consistency["precision"]
    if precision["numerical_dtype"] != "fp32":
        raise ValueError("loss.consistency.precision.numerical_dtype must be fp32")
    if not isinstance(consistency["psd"]["ignore_void"], bool):
        raise ValueError("loss.consistency.psd.ignore_void must be a boolean")
    if consistency["type"] == "psd":
        if consistency["psd"]["loss_resolution"] not in {"state", "full"}:
            raise ValueError(
                "loss.consistency.psd.loss_resolution must be 'state' or 'full'"
            )
        if precision["jvp_dtype"] is not None:
            raise ValueError("PSD does not use JVP; precision.jvp_dtype must be null")
    elif precision["jvp_dtype"] not in {"bf16", "fp32"}:
        raise ValueError("precision.jvp_dtype must be bf16 or fp32")
    if (
        consistency["enabled"]
        and precision["jvp_dtype"] == "bf16"
        and (
            not config["runtime"]["amp"]
            or config["runtime"]["amp_dtype"] != "bf16"
        )
    ):
        raise ValueError(
            "bf16 JVP requires runtime.amp=true and runtime.amp_dtype=bf16"
        )
    if consistency["ecld"]["time_weighting"] not in {"none", "inverse_square"}:
        raise ValueError("ECLD time_weighting must be none or inverse_square")
    if consistency["type"] == "esd":
        esd = consistency["esd"]
        if esd["formulation"] != "stabilized_logit_space":
            raise ValueError(
                "ESD formulation must be stabilized_logit_space"
            )
        if esd["source"] != "discrete_flow_maps":
            raise ValueError("ESD source must be discrete_flow_maps")
        if not isinstance(esd["additional_numerical_safeguards"], bool):
            raise ValueError(
                "ESD additional_numerical_safeguards must be a boolean"
            )
    if stage == "diagonal_pretrain" and consistency["enabled"]:
        raise ValueError("Stage 1 must not enable a consistency loss")
    if stage in {"consistency_distillation", "esd_distillation"}:
        if not consistency["enabled"]:
            raise ValueError("Stage 2 requires loss.consistency.enabled=true")
        if stage == "esd_distillation" and consistency["type"] != "esd":
            raise ValueError("Legacy esd_distillation stage requires consistency.type=esd")
        if not any(
            config["checkpoint"][key]
            for key in ("init_from", "resume", "weights_from")
        ):
            raise ValueError(
                "Stage 2 requires checkpoint.init_from, checkpoint.resume, or "
                "checkpoint.weights_from"
            )
    if stage == "joint_training":
        if not consistency["enabled"]:
            raise ValueError("joint_training requires consistency.enabled=true")
        init_from = config["checkpoint"]["init_from"]
        source_stage = stages["source_pretrain"]
        flow_stage = stages["flow_training"]
        stage2_only_init = (
            stages["enabled"]
            and not source_stage["enabled"]
            and flow_stage["enabled"]
            and flow_stage["start_epoch"] == 0
            and flow_stage["end_epoch"] == training["epochs"]
            and flow_stage["train_flow"]
        )
        if init_from and not stage2_only_init:
            raise ValueError(
                "joint_training forbids checkpoint.init_from unless using a "
                "stage2-only "
                "schedule with source_pretrain disabled and flow_training "
                "covering epochs [0, training.epochs)"
            )
    return config


def apply_overrides(config: dict[str, Any], overrides: Iterable[str]) -> dict[str, Any]:
    result = copy.deepcopy(config)
    overrides = tuple(overrides)
    if any(
        override.split("=", 1)[0].startswith(
            "source.supervision.active_epochs."
        )
        for override in overrides
    ):
        # The unbounded default is omitted from legacy resolved configs.
        result["source"]["supervision"].setdefault(
            "active_epochs",
            copy.deepcopy(DEFAULT_CONFIG["source"]["supervision"]["active_epochs"]),
        )
    if any(
        override.split("=", 1)[0].startswith(
            "source.supervision.weight_schedule."
        )
        for override in overrides
    ):
        # Fixed schedules are omitted from legacy resolved configs; restore only
        # this schema block when the user explicitly overrides the schedule.
        result["source"]["supervision"].setdefault(
            "weight_schedule",
            copy.deepcopy(DEFAULT_CONFIG["source"]["supervision"]["weight_schedule"]),
        )
    override_keys: set[str] = set()
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"Override must have KEY=VALUE form: {override}")
        dotted, raw_value = override.split("=", 1)
        override_keys.add(dotted)
        parts = dotted.split(".")
        cursor: Any = result
        for part in parts[:-1]:
            if not isinstance(cursor, dict) or part not in cursor:
                raise ValueError(f"Unknown override key: {dotted}")
            cursor = cursor[part]
        if not isinstance(cursor, dict) or parts[-1] not in cursor:
            raise ValueError(f"Unknown override key: {dotted}")
        cursor[parts[-1]] = yaml.safe_load(raw_value)
    if (
        "loss.consistency.start_epoch" in override_keys
        and not any(key.startswith("loss.consistency.start.") for key in override_keys)
        and result["loss"]["consistency"]["start"]["unit"] == "epoch"
    ):
        result["loss"]["consistency"]["start"]["value"] = result["loss"]["consistency"]["start_epoch"]
    if (
        {"source.use_loss_align", "source.align_weight"} & override_keys
        and not any(key.startswith("source.supervision.") for key in override_keys)
    ):
        result["source"]["supervision"] = {
            "type": "align" if result["source"]["use_loss_align"] else "none",
            "weight": result["source"]["align_weight"],
            "include_void": False,
        }
    if {
        "model.image_encoder.type", "model.image_encoder.variant"
    } & override_keys:
        aliases = {"t": "tiny", "s": "small", "b": "base", "l": "large"}
        result["model"]["image_encoder"]["variant"] = aliases.get(
            result["model"]["image_encoder"]["variant"],
            result["model"]["image_encoder"]["variant"],
        )
        if (
            "model.image_encoder.type" in override_keys
            and result["model"]["image_encoder"]["type"] in {"swin", "convnext"}
            and "model.image_encoder.pretrained" not in override_keys
        ):
            result["model"]["image_encoder"]["pretrained"] = True
    normalization_context_changed = bool({
        "model.image_encoder.type",
        "augmentation.normalize.enabled",
        "augmentation.imagenet_normalize",
    } & override_keys)
    if (
        normalization_context_changed
        and "model.image_encoder.input_already_normalized" not in override_keys
        and result["model"]["image_encoder"]["type"] in {"swin", "convnext"}
    ):
        result["model"]["image_encoder"]["input_already_normalized"] = bool(
            result["augmentation"]["normalize"]["enabled"]
            or result["augmentation"]["imagenet_normalize"]
        )
    return validate_config(result)


def _load_raw_config(
    path: Path,
    stack: tuple[Path, ...] = (),
) -> tuple[dict[str, Any], list[str]]:
    path = path.expanduser().resolve()
    if path in stack:
        cycle = " -> ".join(str(item) for item in (*stack, path))
        raise ValueError(f"Recursive config extends detected: {cycle}")
    if not path.is_file():
        raise FileNotFoundError(f"Config file does not exist: {path}")
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    extends = raw.pop("extends", None)
    if extends is None:
        parents: list[str] = []
    elif isinstance(extends, str):
        parents = [extends]
    elif (
        isinstance(extends, list)
        and all(isinstance(parent, str) and parent for parent in extends)
    ):
        parents = extends
    else:
        raise ValueError(f"extends must be a string or list of strings: {path}")
    merged: dict[str, Any] = {}
    chain: list[str] = []
    for parent in parents:
        base_path = Path(parent)
        if not base_path.is_absolute():
            base_path = path.parent / base_path
        parent_raw, parent_chain = _load_raw_config(
            base_path, (*stack, path)
        )
        merged = _merge(merged, parent_raw)
        chain.extend(parent_chain)
    merged = _merge(merged, raw)
    chain.append(str(path))
    return merged, chain


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    raw, _config_chain = _load_raw_config(config_path)
    _validate_required(raw)
    _check_unknown(raw, DEFAULT_CONFIG)
    config = _merge(DEFAULT_CONFIG, _expand(raw))
    raw_image_encoder = select(raw, "model.image_encoder", None)
    if raw_image_encoder is not None:
        aliases = {"t": "tiny", "s": "small", "b": "base", "l": "large"}
        config["model"]["image_encoder"]["variant"] = aliases.get(
            config["model"]["image_encoder"]["variant"],
            config["model"]["image_encoder"]["variant"],
        )
        if (
            config["model"]["image_encoder"]["type"] in {"swin", "convnext"}
            and "pretrained" not in raw_image_encoder
        ):
            config["model"]["image_encoder"]["pretrained"] = True
    # Translate legacy source flags only when the new block is absent.
    if select(raw, "source.supervision", None) is None:
        config["source"]["supervision"] = {
            "type": "align" if config["source"]["use_loss_align"] else "none",
            "weight": config["source"]["align_weight"],
            "include_void": False,
        }
    if select(raw, "loss.consistency.start", None) is None:
        config["loss"]["consistency"]["start"] = {
            "unit": "epoch",
            "value": config["loss"]["consistency"]["start_epoch"],
        }
    config["runtime"]["config_path"] = str(config_path)
    return apply_overrides(validate_config(config), overrides)


def save_resolved_config(config: dict[str, Any], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)

from __future__ import annotations

import math
from contextlib import nullcontext

import torch
import torch.nn.functional as F

from adaptive_path import (
    adaptive_lambda,
    adaptive_lambda_derivative,
    bounded_gaussian_variance_maps,
    entropy_adaptive_enabled,
    entropy_scheduler_lambda,
    entropy_scheduler_lambda_derivative,
    path_config as _path_config,
)
from state_space import resize_continuous, state_spatial_size
from source_model import source_statistics, unconditional_source_mean
from training_stages import schedule_value


def _time_view(time: torch.Tensor, ndim: int = 4) -> torch.Tensor:
    if time.ndim != 1:
        raise ValueError(f"time must have shape [B], got {tuple(time.shape)}")
    return time.reshape(time.shape[0], *([1] * (ndim - 1)))


def path_coefficient(
    time: torch.Tensor,
    config: dict | None = None,
    difficulty: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return alpha(t) while keeping raw model time inputs unchanged."""
    path = _path_config(config)
    path_type = path.get("type", "power")
    if path_type == "power":
        return time.pow(float(path.get("exponent", 1.0)))
    if path_type == "linear":
        return time
    if path_type == "entropy_adaptive":
        if difficulty is None:
            raise ValueError("entropy_adaptive path requires pixel difficulty")
        scheduler = path["scheduler"]
        return entropy_scheduler_lambda(
            time, difficulty, beta=float(scheduler["beta"]),
            scheduler_type=scheduler["type"],
            difficulty_gamma=float(scheduler.get("difficulty_gamma", 1.0)),
        )
    raise ValueError(f"Unknown flow path type: {path_type}")


def path_derivative(
    time: torch.Tensor,
    config: dict | None = None,
    difficulty: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return d alpha(t) / dt for the configured path."""
    path = _path_config(config)
    path_type = path.get("type", "power")
    if path_type == "power":
        exponent = float(path.get("exponent", 1.0))
        return exponent * time.pow(exponent - 1.0)
    if path_type == "linear":
        return torch.ones_like(time)
    if path_type == "entropy_adaptive":
        if difficulty is None:
            raise ValueError("entropy_adaptive path requires pixel difficulty")
        scheduler = path["scheduler"]
        return entropy_scheduler_lambda_derivative(
            time, difficulty, beta=float(scheduler["beta"]),
            scheduler_type=scheduler["type"],
            difficulty_gamma=float(scheduler.get("difficulty_gamma", 1.0)),
        )
    raise ValueError(f"Unknown flow path type: {path_type}")


def _state_view(value: torch.Tensor, ndim: int) -> torch.Tensor:
    if value.ndim == 1:
        return _time_view(value, ndim)
    if value.ndim == ndim - 1:
        return value.unsqueeze(1)
    raise ValueError(f"path coefficient has incompatible shape {tuple(value.shape)}")


def linear_path(
    x0: torch.Tensor,
    x1: torch.Tensor,
    time: torch.Tensor,
    config: dict | None = None,
    difficulty: torch.Tensor | None = None,
) -> torch.Tensor:
    """Backward-compatible name for the configurable interpolation path."""
    if x0.shape != x1.shape:
        raise ValueError("x0 and x1 must have the same shape")
    alpha = _state_view(
        path_coefficient(time, config, difficulty), x0.ndim
    ).to(dtype=x0.dtype)
    return (1.0 - alpha) * x0 + alpha * x1


def flow_map(
    x_s: torch.Tensor,
    mean_denoiser: torch.Tensor,
    s: torch.Tensor,
    t: torch.Tensor,
    time_eps: float = 1.0e-5,
    path_config: dict | None = None,
    difficulty: torch.Tensor | None = None,
) -> torch.Tensor:
    """Generalized X_{s,t} using progress alpha(t), with raw s/t inputs."""
    if x_s.shape != mean_denoiser.shape:
        raise ValueError("x_s and mean_denoiser must have identical shapes")
    if s.shape != t.shape or s.ndim != 1:
        raise ValueError("s and t must both have shape [B]")
    alpha_s = path_coefficient(s, path_config, difficulty)
    alpha_t = path_coefficient(t, path_config, difficulty)
    denominator = (1.0 - alpha_s).clamp_min(time_eps)
    gamma = _state_view(
        (alpha_t - alpha_s) / denominator, x_s.ndim
    ).to(dtype=x_s.dtype)
    return x_s + gamma * (mean_denoiser - x_s)


def sample_stage1_times(
    batch_size: int,
    device: torch.device,
    min_time: float = 0.0,
    max_time: float = 1.0,
) -> torch.Tensor:
    return min_time + (max_time - min_time) * torch.rand(batch_size, device=device)


def sample_sorted_times(
    batch_size: int,
    device: torch.device,
    min_time: float = 0.0,
    max_time: float = 1.0,
    min_gap: float = 1.0e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample sorted uniform times and enforce a positive minimum gap safely."""
    times = min_time + (max_time - min_time) * torch.rand(batch_size, 2, device=device)
    times, _ = torch.sort(times, dim=1)
    s, t = times.unbind(dim=1)
    too_close = (t - s) < min_gap
    if too_close.any():
        # Preserve t when possible, otherwise move s left from max_time.
        proposed_t = s + min_gap
        t = torch.where(too_close, proposed_t.clamp_max(max_time), t)
        s = torch.where(too_close & (t - s < min_gap), (t - min_gap).clamp_min(min_time), s)
    if not torch.all(t - s >= min_gap * (1.0 - 1.0e-4)):
        raise RuntimeError("Failed to enforce time_sampling.min_gap")
    return s, t


def sample_ordered_times(
    batch_size: int,
    count: int,
    device: torch.device,
    min_time: float = 0.0,
    max_time: float = 1.0,
    min_gap: float = 1.0e-5,
) -> tuple[torch.Tensor, ...]:
    """Sorted uniform times with rejection for every adjacent minimum gap."""
    if count < 2:
        raise ValueError("count must be at least 2")
    if (count - 1) * min_gap > max_time - min_time:
        raise ValueError("Configured time interval cannot fit all minimum gaps")
    times = min_time + (max_time - min_time) * torch.rand(
        batch_size, count, device=device
    )
    times = torch.sort(times, dim=1).values
    invalid = (times[:, 1:] - times[:, :-1] < min_gap).any(dim=1)
    attempts = 0
    while invalid.any() and attempts < 100:
        replacement = min_time + (max_time - min_time) * torch.rand(
            int(invalid.sum()), count, device=device
        )
        times[invalid] = torch.sort(replacement, dim=1).values
        invalid = (times[:, 1:] - times[:, :-1] < min_gap).any(dim=1)
        attempts += 1
    if invalid.any():
        fallback = torch.linspace(
            min_time, max_time, count, device=device, dtype=times.dtype
        )
        times[invalid] = fallback
    return tuple(times.unbind(dim=1))


def sample_consistency_times(
    loss_type: str,
    batch_size: int,
    device: torch.device,
    min_time: float = 0.0,
    max_time: float = 1.0,
    min_gap: float = 1.0e-5,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    if loss_type == "psd":
        s, u, t = sample_ordered_times(
            batch_size, 3, device, min_time, max_time, min_gap
        )
        return s, u, t
    if loss_type in {"csd", "ecld", "esd"}:
        s, t = sample_ordered_times(
            batch_size, 2, device, min_time, max_time, min_gap
        )
        return s, None, t
    raise ValueError(f"Unknown consistency loss: {loss_type}")


def source_alignment_map_from_indices(
    mu_full: torch.Tensor,
    target_full: torch.Tensor,
    *,
    num_classes: int,
    eps: float,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """One-hot-free equivalent of mean((normalize(mu) - normalize(e_y))**2)."""
    if mu_full.shape != (
        target_full.shape[0], num_classes, *target_full.shape[-2:]
    ):
        raise ValueError(
            f"mu_full shape {tuple(mu_full.shape)} is incompatible with "
            f"target_full {tuple(target_full.shape)} and {num_classes} classes"
        )
    in_range = (target_full >= 0) & (target_full < num_classes)
    if valid_mask is None:
        if not bool(in_range.all()):
            raise ValueError("target_full contains an out-of-range class index")
        gather_mask = in_range
    else:
        if valid_mask.shape != target_full.shape:
            raise ValueError("valid_mask and target_full must have identical shapes")
        valid_mask = valid_mask.to(device=target_full.device, dtype=torch.bool)
        if bool((valid_mask & ~in_range).any()):
            raise ValueError("a valid target pixel contains an out-of-range class index")
        gather_mask = valid_mask & in_range
    safe_target = torch.where(
        gather_mask, target_full, torch.zeros_like(target_full)
    )
    mu_norm = F.normalize(mu_full, dim=1, eps=eps)
    target_component = mu_norm.gather(
        1, safe_target.unsqueeze(1)
    ).squeeze(1)
    # F.normalize(one_hot, eps) has magnitude 1/max(1, eps).
    target_scale = 1.0 / max(1.0, float(eps))
    return (
        mu_norm.square().sum(dim=1)
        + target_scale**2
        - 2.0 * target_scale * target_component
    ) / num_classes


def sample_symmetric_dirichlet(
    shape: tuple[int, int, int, int],
    alpha: float,
    *,
    device: torch.device,
    seed: int | None = None,
) -> torch.Tensor:
    """Sample per-pixel symmetric Dirichlet noise in FP32."""
    batch, classes, height, width = shape
    if alpha <= 0:
        raise ValueError("Dirichlet alpha must be positive")

    def draw() -> torch.Tensor:
        concentration = torch.full(
            (classes,), float(alpha), device=device, dtype=torch.float32
        )
        return torch.distributions.Dirichlet(concentration).sample(
            (batch, height, width)
        ).permute(0, 3, 1, 2)

    if seed is None:
        return draw()
    cuda_devices: list[int] = []
    if device.type == "cuda":
        cuda_devices = [
            torch.cuda.current_device() if device.index is None else device.index
        ]
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(int(seed))
        return draw()


def sample_image_simplex_components(
    mu: torch.Tensor,
    *,
    lambda_value: float,
    temperature: float,
    dirichlet_alpha: float,
    dirichlet_noise: torch.Tensor | None = None,
    seed: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Return q, Dirichlet epsilon, and their production simplex mixture."""
    lambda_value = float(lambda_value)
    temperature = float(temperature)
    dirichlet_alpha = float(dirichlet_alpha)
    if not 0 <= lambda_value <= 1:
        raise ValueError("lambda_value must be in [0,1]")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if dirichlet_alpha <= 0:
        raise ValueError("dirichlet_alpha must be positive")
    probability = torch.softmax(mu.float() / temperature, dim=1)
    if dirichlet_noise is not None:
        if dirichlet_noise.shape != mu.shape:
            raise ValueError("Dirichlet noise and source mean must have identical shapes")
        noise = dirichlet_noise.float()
    elif lambda_value == 1.0:
        noise = None
        x0_fp32 = probability
    else:
        noise = sample_symmetric_dirichlet(
            tuple(mu.shape), dirichlet_alpha, device=mu.device, seed=seed
        )
    if noise is not None:
        x0_fp32 = lambda_value * probability + (1.0 - lambda_value) * noise
    return probability, noise, x0_fp32.to(dtype=mu.dtype)


def _sample_image_simplex_mixture(
    mu: torch.Tensor,
    parameters: dict,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Sample lambda*softmax(mu/T) + (1-lambda)*Dirichlet(alpha)."""
    lambda_value = float(parameters["lambda"])
    temperature = float(parameters["temperature"])
    dirichlet_alpha = float(parameters["dirichlet_alpha"])
    probability, _, x0 = sample_image_simplex_components(
        mu,
        lambda_value=lambda_value,
        temperature=temperature,
        dirichlet_alpha=dirichlet_alpha,
    )
    x0_fp32 = x0.float()
    entropy = -(
        probability * probability.clamp_min(torch.finfo(torch.float32).tiny).log()
    ).sum(dim=1)
    stats = {
        "source_prior_lambda": mu.new_tensor(lambda_value),
        "source_prior_temperature": mu.new_tensor(temperature),
        "source_prior_dirichlet_alpha": mu.new_tensor(dirichlet_alpha),
        "source_x0_sum_error": (x0_fp32.sum(dim=1) - 1.0).abs().amax(),
        "source_x0_min": x0_fp32.amin(),
        "source_x0_max": x0_fp32.amax(),
        "source_probability_entropy": entropy.mean(),
    }
    return x0_fp32.to(dtype=mu.dtype), stats


def sample_image_bounded_gaussian(
    mu_raw: torch.Tensor,
    *,
    amplitude: float,
    temperature: float,
    sigma: float | torch.Tensor,
    epsilon: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the bounded state mean and sample x0 without changing raw logits."""
    amplitude = float(amplitude)
    temperature = float(temperature)
    sigma_is_tensor = torch.is_tensor(sigma)
    sigma_value = sigma if sigma_is_tensor else float(sigma)
    if amplitude <= 0:
        raise ValueError("amplitude must be positive")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if sigma_is_tensor:
        if sigma_value.shape != (mu_raw.shape[0], *mu_raw.shape[-2:]):
            raise ValueError("sigma map must have shape [B,H,W]")
        if bool((sigma_value < 0).any()):
            raise ValueError("sigma must be non-negative")
    elif sigma_value < 0:
        raise ValueError("sigma must be non-negative")
    mu_state = amplitude * torch.tanh(mu_raw / temperature)
    if epsilon is None:
        epsilon = torch.randn_like(mu_raw)
    elif epsilon.shape != mu_raw.shape:
        raise ValueError("epsilon and mu_raw must have identical shapes")
    epsilon = epsilon.to(device=mu_raw.device, dtype=mu_raw.dtype)
    if sigma_is_tensor:
        sigma_state = sigma_value.to(device=mu_raw.device, dtype=mu_raw.dtype)[:, None]
        x0 = mu_state + sigma_state * epsilon
    else:
        # Keep the legacy scalar operation unchanged for variance.type=fixed.
        x0 = mu_state + sigma_value * epsilon
    return mu_state, x0


def source_supervision_schedule(
    supervision: dict,
    optimizer_step: int,
    epoch_index: int = 0,
) -> tuple[float, float]:
    """Resolve source supervision weight from epoch or optimizer update count."""
    if int(optimizer_step) < 0:
        raise ValueError("optimizer_step must be non-negative")
    weight = supervision.get("weight")
    fallback = 0.0 if weight is None else float(weight)
    return schedule_value(
        supervision.get("weight_schedule", {"type": "fixed"}),
        epoch_index=epoch_index,
        optimizer_step=optimizer_step,
        fallback=fallback,
    )


def source_supervision_active(supervision: dict, epoch_index: int) -> bool:
    """Return whether source supervision is enabled for this zero-based epoch."""
    if isinstance(epoch_index, bool) or not isinstance(epoch_index, int):
        raise ValueError("epoch_index must be an integer")
    if epoch_index < 0:
        raise ValueError("epoch_index must be non-negative")
    active_epochs = supervision.get("active_epochs")
    if active_epochs is None:
        return True
    start = int(active_epochs["start"])
    end = active_epochs["end"]
    return epoch_index >= start and (end is None or epoch_index < int(end))


def variance_only_kl(logvar: torch.Tensor, target_std: float) -> torch.Tensor:
    """KL[N(mu, exp(logvar)) || N(mu, target_std**2)] in FP32.

    The two distributions intentionally share the same mean, so this objective
    contains no mean term and cannot directly create a gradient for ``mu``.
    """
    target_var = float(target_std) ** 2
    logvar_fp32 = logvar.float()
    variance = torch.exp(logvar_fp32)
    loss = 0.5 * torch.mean(
        variance / target_var
        - logvar_fp32
        + logvar_fp32.new_tensor(target_var).log()
        - 1.0
    )
    if not torch.isfinite(loss):
        raise FloatingPointError("variance regularization contains NaN or Inf")
    return loss


def sample_prior(
    config: dict,
    image: torch.Tensor,
    target_one_hot_state: torch.Tensor | None,
    source_model,
    *,
    target_full: torch.Tensor | None = None,
    valid_mask_full: torch.Tensor | None = None,
    sample_state: bool = True,
    sampling_mode: str = "training",
    optimizer_step: int = 0,
    epoch_index: int = 0,
    source_trainable: bool | None = None,
    retain_source_tensors: bool = False,
    condition_drop_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Sample state-resolution x0 and compute optional full-resolution supervision."""
    if sampling_mode not in {"training", "inference"}:
        raise ValueError("sampling_mode must be training or inference")
    factor = config.get("model", {}).get("state_downsample_factor", 1)
    expected_size = state_spatial_size(image, factor)
    batch, _, height, width = (
        target_one_hot_state.shape
        if target_one_hot_state is not None
        else (
            image.shape[0], config["dataset"]["num_classes"], *expected_size
        )
    )
    if (height, width) != expected_size:
        raise AssertionError(
            f"target state {(height, width)} != image-derived state {expected_size}"
        )
    classes = config["dataset"]["num_classes"]
    source = config["source"]
    cfg_enabled = bool(config.get("cfg", {}).get("enabled", False))
    cfg_method = config.get("cfg", {}).get("method", "standard")
    if condition_drop_mask is not None:
        if not cfg_enabled or sampling_mode != "training":
            raise ValueError(
                "condition_drop_mask is only valid for CFG training"
            )
        if condition_drop_mask.shape != (batch,) or condition_drop_mask.dtype != torch.bool:
            raise ValueError("condition_drop_mask must be boolean with shape [B]")
        condition_drop_mask = condition_drop_mask.to(device=image.device)
        source_model._last_condition_drop_mask = (
            condition_drop_mask.detach().clone()
        )
    dtype = image.dtype
    zero = image.sum() * 0.0
    if source["prior_type"] == "gaussian":
        x0 = torch.randn(
            batch, classes, height, width, device=image.device, dtype=dtype
        ) * source["prior_noise_std"]
        stats = {
            "loss_source_var": zero, "loss_source_align": zero,
            "loss_source_ce": zero, "loss_source_supervision": zero,
            "weighted_var": zero, "weighted_align": zero,
            "weighted_source_supervision": zero,
            "source_x0_abs": x0.detach().abs().mean(),
        }
        if target_one_hot_state is not None:
            stats["target_x1_abs"] = target_one_hot_state.detach().abs().mean()
        if retain_source_tensors:
            stats["_source_mu"] = torch.zeros_like(x0)
            prior_std = float(source["prior_noise_std"])
            stats["_source_sigma"] = torch.full(
                (batch, 1, height, width), prior_std,
                device=x0.device, dtype=torch.float32,
            )
            stats["_source_logvar"] = torch.full_like(
                stats["_source_sigma"], 2.0 * math.log(prior_std)
            )
        return x0, stats
    if source["prior_type"] == "dirichlet":
        concentration = torch.ones(classes, device=image.device, dtype=torch.float32)
        x0 = torch.distributions.Dirichlet(concentration).sample(
            (batch, height, width)
        ).permute(0, 3, 1, 2).to(dtype=dtype)
        stats = {
            "loss_source_var": zero, "loss_source_align": zero,
            "loss_source_ce": zero, "loss_source_supervision": zero,
            "weighted_var": zero, "weighted_align": zero,
            "weighted_source_supervision": zero,
            "source_x0_abs": x0.detach().abs().mean(),
        }
        if target_one_hot_state is not None:
            stats["target_x1_abs"] = target_one_hot_state.detach().abs().mean()
        return x0, stats
    if source_model is None:
        raise RuntimeError(
            f"source.prior_type={source['prior_type']} requires a source model"
        )

    source_frozen = (
        bool(source.get("freeze", False))
        if source_trainable is None else not bool(source_trainable)
    )
    source_context = torch.no_grad() if source_frozen else nullcontext()
    simplex_stats: dict[str, torch.Tensor] = {}
    variance_stats: dict[str, torch.Tensor] = {}
    bounded_sigma_map: torch.Tensor | None = None
    mu_state: torch.Tensor | None = None
    with source_context:
        if source["prior_type"] == "image_gaussian":
            if condition_drop_mask is not None and cfg_method == "standard":
                conditional_mu, logvar = source_statistics(source_model, image)
                unconditional_mu = unconditional_source_mean(
                    source_model,
                    batch_size=batch,
                    spatial_size=(height, width),
                    dtype=conditional_mu.dtype,
                    device=conditional_mu.device,
                )
                selector = condition_drop_mask[:, None, None, None]
                mu = torch.where(selector, unconditional_mu, conditional_mu)
                if sample_state:
                    sigma = torch.exp(0.5 * logvar.float()).to(mu.dtype)
                    x0 = mu + sigma * torch.randn_like(mu)
                else:
                    x0 = mu
            elif sample_state:
                x0, mu, logvar = source_model(image)
            else:
                mu, logvar = source_statistics(source_model, image)
                x0 = mu
        else:
            if (
                source["prior_type"] == "image_simplex_mixture"
                and getattr(source_model, "forward_statistics", None) is None
            ):
                raise RuntimeError(
                    "image_simplex_mixture requires source_model.forward_statistics"
                )
            mu, logvar = source_statistics(source_model, image)
            x0 = mu
        if source["prior_type"] == "image_bounded_gaussian":
            amplitude = float(source["bounded_gaussian"]["amplitude"])
            temperature = float(source["bounded_gaussian"]["temperature"])
            sigma_value = float(source["fixed_std"])
            variance_config = source["bounded_gaussian"]["variance"]
            if sample_state:
                if variance_config["type"] == "entropy_adaptive":
                    entropy, variance_difficulty, variance_map, bounded_sigma_map = (
                        bounded_gaussian_variance_maps(
                            mu, base_std=sigma_value,
                            variance_type="entropy_adaptive",
                            rho=float(variance_config["rho"]),
                            normalization=variance_config["normalization"],
                            eps=float(variance_config["eps"]),
                        )
                    )
                    sampling_sigma: float | torch.Tensor = bounded_sigma_map
                    variance_stats = {
                        "source_variance_entropy_mean": entropy.mean(),
                        "source_variance_difficulty_mean": variance_difficulty.mean(),
                        "source_variance_difficulty_min": variance_difficulty.amin(),
                        "source_variance_difficulty_max": variance_difficulty.amax(),
                        "source_variance_mean": variance_map.mean(),
                        "source_variance_min": variance_map.amin(),
                        "source_variance_max": variance_map.amax(),
                        "source_std_min": bounded_sigma_map.amin(),
                        "source_std_max": bounded_sigma_map.amax(),
                        "source_std_adaptation_rho": mu.new_tensor(
                            float(variance_config["rho"])
                        ),
                        # Legacy dashboard key retained; rho controls std directly.
                        "source_variance_rho": mu.new_tensor(float(variance_config["rho"])),
                        "source_variance_adaptive": mu.new_tensor(1.0),
                    }
                else:
                    sampling_sigma = sigma_value
                    variance_stats = {
                        "source_std_adaptation_rho": mu.new_tensor(0.0),
                        "source_variance_rho": mu.new_tensor(0.0),
                        "source_variance_adaptive": mu.new_tensor(0.0),
                    }
                mu_state, x0 = sample_image_bounded_gaussian(
                    mu, amplitude=amplitude, temperature=temperature,
                    sigma=sampling_sigma
                )
            else:
                mu_state = amplitude * torch.tanh(mu / temperature)
                x0 = mu_state
        if sample_state and source["prior_type"] == "image_simplex_mixture":
            x0, simplex_stats = _sample_image_simplex_mixture(
                mu, source["simplex_prior"][sampling_mode]
            )
    assert x0.shape == mu.shape
    assert x0.shape[:2] == (batch, classes)
    expected_logvar_channels = (
        1 if source.get("variance_mode", "channelwise") == "pixel_shared"
        else classes
    )
    assert logvar.shape == (batch, expected_logvar_channels, height, width), (
        "source logvar must have shape "
        f"[{batch},{expected_logvar_channels},{height},{width}], "
        f"got {tuple(logvar.shape)}"
    )
    assert x0.shape[-2:] == (height, width), (
        f"source state {x0.shape[-2:]} != target state {(height, width)}"
    )
    fixed_std = getattr(source_model, "fixed_std", None)
    frozen_task_without_supervision = (
        source.get("type") == "task_finetuned_segformer"
        and source.get("freeze", False)
        and source.get("supervision", {}).get("type") in {None, "none"}
    )
    source_zero = image.new_zeros(()) if frozen_task_without_supervision else zero
    variance_regularization = source.get("variance_regularization", {})
    variance_regularization_enabled = bool(
        variance_regularization.get("enabled", False)
    )
    target_std = float(variance_regularization.get("target_std", 1.0))
    variance_weight = float(
        variance_regularization.get("weight", source.get("var_weight", 0.0))
        if variance_regularization_enabled
        else source.get("var_weight", 0.0)
    )
    variance_is_trainable = (
        source["prior_type"] not in {
            "image_bounded_gaussian", "image_simplex_mixture"
        }
        and fixed_std is None
        and not source_frozen
    )
    if not variance_is_trainable:
        loss_var = source_zero
    elif variance_regularization_enabled:
        loss_var = variance_only_kl(logvar, target_std)
    else:
        # Legacy learned-logvar objective retained unchanged.
        loss_var = 0.5 * torch.mean(torch.exp(logvar) - logvar - 1.0)
    supervision = source.get("supervision") or {}
    configured_supervision_type = supervision.get("type")
    if configured_supervision_type is not None:
        supervision_type = configured_supervision_type
        supervision_weight = (
            source["align_weight"]
            if supervision.get("weight") is None
            else float(supervision["weight"])
        )
    else:
        supervision_type = "align" if source.get("use_loss_align", False) else "none"
        supervision_weight = float(source.get("align_weight", 0.0))
    scheduled_weight, schedule_progress = source_supervision_schedule(
        supervision, optimizer_step, epoch_index
    )
    supervision_is_active = source_supervision_active(supervision, epoch_index)
    if (
        supervision_type in {"align", "cross_entropy"}
        and (
            supervision.get("weight") is not None
            or supervision.get("weight_schedule", {}).get("type") == "linear"
        )
    ):
        supervision_weight = scheduled_weight
    if source_frozen or not supervision_is_active:
        # The source still runs for mu/entropy/x0, but supervision is neither
        # evaluated nor added to the optimization objective.
        supervision_type = "none"
        supervision_weight = 0.0
    if (
        supervision_type in {"align", "cross_entropy"}
        and target_one_hot_state is not None
        and target_full is None
    ):
        raise ValueError(
            f"source supervision {supervision_type!r} requires integer target_full"
        )

    loss_align = source_zero
    loss_ce = source_zero
    if supervision_type == "align" and target_full is not None:
        mu_full = resize_continuous(mu, target_full.shape[-2:])
        alignment_map = source_alignment_map_from_indices(
            mu_full,
            target_full,
            num_classes=classes,
            eps=source["align_eps"],
            valid_mask=valid_mask_full,
        )
        if valid_mask_full is None:
            loss_align = alignment_map.mean()
        else:
            assert valid_mask_full.shape == target_full.shape
            weights = valid_mask_full.to(
                device=mu.device, dtype=alignment_map.dtype
            )
            loss_align = (
                (alignment_map * weights).sum() / weights.sum().clamp_min(1.0)
            )
    elif supervision_type == "cross_entropy" and target_full is not None:
        mu_full = resize_continuous(mu, target_full.shape[-2:])
        include_void = bool(supervision.get("include_void", False))
        ignore_index = (
            None if include_void else config.get("loss", {}).get("ignore_index")
        )
        loss_map = F.cross_entropy(
            mu_full,
            target_full,
            reduction="none",
            ignore_index=-100 if ignore_index is None else ignore_index,
        )
        source_valid_mask = None if include_void else valid_mask_full
        if source_valid_mask is None:
            loss_ce = loss_map.mean()
        else:
            assert source_valid_mask.shape == target_full.shape
            weights = source_valid_mask.to(loss_map)
            loss_ce = (loss_map * weights).sum() / weights.sum().clamp_min(1.0)
    loss_supervision = loss_align if supervision_type == "align" else loss_ce
    weighted_supervision = supervision_weight * loss_supervision
    if source["prior_type"] == "image_bounded_gaussian":
        sigma = (
            bounded_sigma_map.detach()
            if bounded_sigma_map is not None
            else mu.new_tensor(float(source["fixed_std"]))
        )
    else:
        logvar_fp32 = logvar.detach().float()
        variance = torch.exp(logvar_fp32)
        sigma = torch.exp(0.5 * logvar_fp32)
        if not torch.isfinite(variance).all() or not torch.isfinite(sigma).all():
            raise FloatingPointError("source variance or sigma contains NaN or Inf")
    if source["prior_type"] == "image_bounded_gaussian":
        variance = sigma.float().square()
    target_variance = target_std**2
    stats = {
        "loss_source_var": loss_var,
        "loss_source_align": loss_align,
        "loss_source_ce": loss_ce,
        "loss_source_supervision": loss_supervision,
        "weighted_var": variance_weight * loss_var,
        # weighted_align is a legacy dashboard/checkpoint-stat alias.
        "weighted_align": weighted_supervision,
        "weighted_source_supervision": weighted_supervision,
        "source_mu_abs": mu.detach().abs().mean(),
        "source_mu_min": mu.detach().amin(),
        "source_mu_max": mu.detach().amax(),
        "source_logvar_mean": logvar.detach().mean(),
        "source_logvar_std": logvar.detach().float().std(unbiased=False),
        "source_logvar_min": logvar.detach().amin(),
        "source_logvar_max": logvar.detach().amax(),
        "source_sigma_mean": sigma.mean(),
        "source_sigma_std": sigma.float().std(unbiased=False),
        "source_sigma_min": sigma.amin(),
        "source_sigma_max": sigma.amax(),
        "source_variance_mean": variance.mean(),
        "source_variance_std": variance.float().std(unbiased=False),
        "source_variance_min": variance.amin(),
        "source_variance_max": variance.amax(),
        "source_target_std": mu.new_tensor(target_std),
        "source_target_variance": mu.new_tensor(target_variance),
        "source_variance_ratio": variance.mean() / target_variance,
        "source_x0_abs": x0.detach().abs().mean(),
        "source_frozen": mu.new_tensor(float(source_frozen)),
        "source_supervision_active": mu.new_tensor(float(supervision_is_active)),
        "source_checkpoint_loaded": mu.new_tensor(float(
            getattr(source_model, "_source_checkpoint_loaded", bool(source.get("checkpoint")))
        )),
        "source_ce_raw": loss_ce.detach(),
        "source_ce_effective_weight": mu.new_tensor(
            supervision_weight if configured_supervision_type == "cross_entropy" else 0.0
        ),
        "source_ce_weighted": (
            supervision_weight * loss_ce
            if configured_supervision_type == "cross_entropy" else source_zero
        ).detach(),
        "source_ce_schedule_progress": mu.new_tensor(schedule_progress),
        "source_optimizer_step": mu.new_tensor(float(optimizer_step)),
    }
    if condition_drop_mask is not None:
        stats.update({
            "cfg_dropout_ratio": condition_drop_mask.float().mean().detach(),
            "cfg_dropout_count": condition_drop_mask.sum().detach(),
        })
    if mu_state is not None:
        stats.update({
            "source_mu_raw_abs": mu.detach().abs().mean(),
            "source_mu_raw_min": mu.detach().amin(),
            "source_mu_raw_max": mu.detach().amax(),
            "source_mu_state_abs": mu_state.detach().abs().mean(),
            "source_mu_state_min": mu_state.detach().amin(),
            "source_mu_state_max": mu_state.detach().amax(),
            "source_amplitude": mu.new_tensor(
                float(source["bounded_gaussian"]["amplitude"])
            ),
            "source_bounded_temperature": mu.new_tensor(
                float(source["bounded_gaussian"]["temperature"])
            ),
        })
    stats.update({key: value.detach() for key, value in simplex_stats.items()})
    stats.update({key: value.detach() for key, value in variance_stats.items()})
    if simplex_stats:
        stats["source_prior_mode"] = mu.new_tensor(
            0.0 if sampling_mode == "training" else 1.0
        )
    if target_one_hot_state is not None:
        stats["target_x1_abs"] = target_one_hot_state.detach().abs().mean()
        assert x0.shape == target_one_hot_state.shape
    if entropy_adaptive_enabled(config):
        # Internal non-scalar payload consumed by training/inference in this batch.
        stats["_path_source_state"] = mu.detach()
    # A tuple retains no tensor storage and lets optional first-batch diagnostics
    # report the source resolution without changing the source model API.
    if config.get("runtime", {}).get("debug_first_batch_shapes", False):
        stats["_debug_mu_raw_shape"] = tuple(mu.shape)
    if retain_source_tensors:
        # Inference-only diagnostic payload from the exact source forward that
        # produced the returned x0. No sampling or forward pass is repeated.
        stats["_source_mu"] = mu.detach()
        stats["_source_logvar"] = logvar.detach()
        stats["_source_sigma"] = sigma.detach()
    return x0, stats


def make_time_grid(num_steps: int, device: torch.device) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if num_steps <= 0:
        raise ValueError("evaluation.num_steps must be positive")
    grid = torch.linspace(0.0, 1.0, num_steps + 1, device=device)
    return [(grid[index], grid[index + 1]) for index in range(num_steps)]

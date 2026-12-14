"""Best-checkpoint selection, separate from diagnostic mIoU tracking."""
import math


def update_best_selection(selection, state, metrics, epoch):
    """Update serializable selection state; after_epoch is exclusive (1-based)."""
    if epoch <= selection["after_epoch"]:
        return False
    metric = selection["metric"]
    if metric not in metrics:
        raise ValueError(f"Best checkpoint metric {metric!r} missing from validation")
    value = float(metrics[metric])
    if not math.isfinite(value):
        return False
    previous = getattr(state, "best_selection", None)
    same_policy = previous is not None and previous.get("policy") == selection
    improved = not same_policy or (
        value < previous["value"] if selection["mode"] == "min"
        else value > previous["value"]
    )
    if improved:
        state.best_selection = {
            "policy": dict(selection), "value": value, "epoch": epoch,
        }
    return improved

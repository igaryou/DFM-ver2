import copy
from types import SimpleNamespace

import pytest

from checkpoint_selection import update_best_selection
from config import load_config


POLICY = {"metric": "ged32", "mode": "min", "after_epoch": 599}


def test_ged_excludes_boundary_and_minimizes_only_eligible_evaluations():
    state = SimpleNamespace(best_selection=None)
    assert not update_best_selection(POLICY, state, {"ged32": 0.01}, 599)
    assert state.best_selection is None
    assert update_best_selection(POLICY, state, {"ged32": 0.3}, 700)
    assert not update_best_selection(POLICY, state, {"ged32": 0.4}, 800)
    assert not update_best_selection(POLICY, state, {"ged32": 0.3}, 900)
    assert update_best_selection(POLICY, state, {"ged32": 0.2}, 1000)
    assert state.best_selection["epoch"] == 1000


def test_restored_policy_keeps_best_and_changed_policy_starts_fresh():
    state = SimpleNamespace(best_selection=None)
    update_best_selection(POLICY, state, {"ged32": 0.2}, 700)
    restored = SimpleNamespace(best_selection=copy.deepcopy(state.best_selection))
    assert not update_best_selection(POLICY, restored, {"ged32": 0.3}, 800)
    assert update_best_selection(POLICY, restored, {"ged32": 0.1}, 900)
    hm = {"metric": "hm_iou32", "mode": "max", "after_epoch": 599}
    assert update_best_selection(hm, restored, {"hm_iou32": 0.6}, 900)
    assert not update_best_selection(hm, restored, {"hm_iou32": 0.5}, 1000)


def test_missing_and_nonfinite_metrics():
    state = SimpleNamespace(best_selection=None)
    with pytest.raises(ValueError, match="missing"):
        update_best_selection(POLICY, state, {"mIoU": 0.9}, 700)
    for value in [float("nan"), float("inf"), float("-inf")]:
        assert not update_best_selection(POLICY, state, {"ged32": value}, 700)


def test_lidc_selection_config_and_validation():
    path = "configs/lidc/psd/segformer_source_align_resume500.yaml"
    assert load_config(path)["checkpoint"]["selection"] == POLICY
    for overrides in [
        ["checkpoint.selection.mode=max"],
        ["checkpoint.selection.metric=ged64"],
        ["checkpoint.selection.after_epoch=-1"],
    ]:
        with pytest.raises(ValueError):
            load_config(path, overrides)
    hm = load_config(path, [
        "checkpoint.selection.metric=hm_iou32", "checkpoint.selection.mode=max"
    ])
    assert hm["checkpoint"]["selection"]["metric"] == "hm_iou32"


def test_selection_survives_real_checkpoint_resume(tmp_path):
    import torch
    from checkpoint import checkpoint_payload, initialize_or_resume, save_checkpoint

    config = load_config("configs/cityscapes/ecld/joint.yaml")
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=3)
    state = SimpleNamespace(best_selection=None)
    update_best_selection(POLICY, state, {"ged32": 0.2}, 700)
    payload = checkpoint_payload(
        config=config, epoch=800, global_step=13, model=model, source_model=None,
        optimizer=optimizer, scheduler=scheduler, scaler=None,
        metrics={"best_mIoU": 0.9, "best_selection": state.best_selection},
    )
    config["checkpoint"]["resume"] = str(save_checkpoint(payload, tmp_path, "latest.pt"))
    restored = initialize_or_resume(config, model, None, optimizer, scheduler, None)
    assert restored.best_selection == state.best_selection
    assert not update_best_selection(POLICY, restored, {"ged32": 0.3}, 900)
    assert update_best_selection(POLICY, restored, {"ged32": 0.1}, 1000)


def test_lidc_validation_only_saving_disables_step_triggers():
    from trainer import _optimizer_step_validation_trigger, _optimizer_step_checkpoint_due

    c = load_config("configs/lidc/psd/segformer_source_align_start501.yaml")
    assert c["checkpoint"]["save_only_validation_epochs"] is True
    assert c["training"]["validation_epochs"] == [1, 500, 599, 700, 800, 900, 1000]
    c["training"]["checkpoint_interval_steps"] = 1
    c["evaluation"]["interval"] = {"unit": "optimizer_step", "value": 1}
    assert not _optimizer_step_checkpoint_due(c, 1)
    assert _optimizer_step_validation_trigger(c, 1) is None
    assert _optimizer_step_validation_trigger(c, c["training"]["max_optimizer_steps"]) is None

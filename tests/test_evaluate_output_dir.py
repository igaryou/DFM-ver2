from config import load_config
from evaluate import evaluation_output_dir


CONFIG = "configs/cityscapes/original/psd/joint_crossflow_cfg_256x512_800ep.yaml"


def test_fixed_std_evaluations_have_distinct_output_directories():
    config = load_config(CONFIG, ["evaluation.num_steps=5"])
    paths = []
    for std in [0.5, 1.0, 1.000001, 1.5]:
        config["source"]["fixed_std"] = std
        path = evaluation_output_dir(config, "/tmp/latest.pt")
        assert path.relative_to(config["experiment"]["output_dir"]).parts == (
            "eval", repr(std), "1", "5", "latest_cfg_on_w1.5"
        )
        paths.append(path)
    assert len(set(paths)) == 4
    config["evaluation"]["cfg"]["enabled"] = False
    assert evaluation_output_dir(config, "best.pt").name == "best_cfg_off"


def test_learned_variance_is_not_labeled_as_fixed_std():
    config = load_config(CONFIG)
    config["source"]["learned_logvar"] = True
    config["source"]["fixed_std"] = None
    assert evaluation_output_dir(config, "best.pt").relative_to(
        config["experiment"]["output_dir"]
    ).parts[1] == "learned_std"


def test_sample_and_step_hierarchy_and_requested_root():
    root = "/home/igarashi_25/DFM/results/cityscapes/original/base_256x512_800ep_ver5_align_weight_0.1"
    config = load_config(CONFIG, [f"experiment.output_dir={root}", "source.fixed_std=0.3"])
    paths = []
    for samples in [1, 2]:
        for steps in [1, 5, 15, 30]:
            config["evaluation"].update(num_samples=samples, num_steps=steps)
            path = evaluation_output_dir(config, "latest.pt")
            assert str(path) == f"{root}/eval/0.3/{samples}/{steps}/latest_cfg_on_w1.5"
            paths.append(path)
    assert len(set(paths)) == 8

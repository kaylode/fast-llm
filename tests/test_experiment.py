from pathlib import Path

import pytest
from pydantic import ValidationError

from fastllm.experiment import Experiment, benchmark_step, judge_steps, load_experiment, run_experiment

CONFIGS = sorted((Path(__file__).parents[1] / "configs" / "experiments").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_shipped_configs_validate(path):
    exp = load_experiment(path)
    assert exp.name == path.stem  # file name and run name agree


def test_unknown_keys_and_values_are_rejected():
    base = {"name": "x", "pipeline": "round2-vllm"}
    with pytest.raises(ValidationError):
        Experiment.model_validate({**base, "overides": {}})                      # typo in a key
    with pytest.raises(ValidationError):
        Experiment.model_validate({**base, "overrides": {"routing_mode": "magic"}})
    with pytest.raises(ValidationError):
        Experiment.model_validate({**base, "pipeline": "round3"})
    with pytest.raises(ValidationError):
        Experiment.model_validate({**base, "judges": [{"model": "gpt"}]})
    with pytest.raises(ValidationError):
        Experiment.model_validate({**base, "name": "../escape"})


def test_overrides_map_to_pipeline_settings():
    exp = Experiment.model_validate({
        "name": "r2", "pipeline": "round2-vllm", "devices": "0", "allow_code_exec": True, "limit": 5,
        "overrides": {"routing_mode": "llm", "use_python_code": True, "match_choices": False},
        "env": {"VLLM_USE_V1": "0"},
    })
    cmd, env = benchmark_step(exp)
    assert env == {"FASTLLM_ROUTING_MODE": "llm", "FASTLLM_USE_PYTHON_CODE": "1", "FASTLLM_MATCH_CHOICES": "0",
                   "VLLM_USE_V1": "0", "CUDA_VISIBLE_DEVICES": "0"}
    assert cmd[3:] == ["benchmark", "--pipeline", "round2-vllm", "--results-dir", "results", "--name", "r2",
                       "--seed", "42", "--limit", "5", "--allow-code-exec"]


def test_one_judge_step_per_judge():
    exp = Experiment.model_validate({"name": "r", "pipeline": "hf-baseline", "judges": [
        {"model": "hf:google/gemma-3-4b-it", "devices": "1"}, {"model": "sglang", "max_tokens": None}]})
    steps = judge_steps(exp)
    assert [s[0][s[0].index("--name") + 1] for s in steps] == ["r-judged-gemma-3-4b-it", "r-judged-sglang"]
    assert steps[0][1] == {"CUDA_VISIBLE_DEVICES": "1"} and "--judge-max-tokens" not in steps[1][0]


def test_run_refuses_to_overwrite_and_judges_need_predictions(tmp_path, capsys):
    cfg = tmp_path / "e.yaml"
    cfg.write_text(f"name: e\npipeline: hf-baseline\nresults_dir: {tmp_path}/results\n")
    assert run_experiment(cfg, only="judge") == 2                     # nothing to judge yet
    (tmp_path / "results" / "e").mkdir(parents=True)
    assert run_experiment(cfg) == 2                                   # would overwrite a run
    assert "already exists" in capsys.readouterr().out


def test_cli_overrides_are_recorded_in_the_effective_config(tmp_path, monkeypatch):
    import subprocess

    import yaml

    cfg = tmp_path / "e.yaml"
    cfg.write_text(f"name: e\npipeline: hf-baseline\ndata: [a.csv]\nresults_dir: {tmp_path}/r\n")

    def fake_run(cmd, env):  # the benchmark "succeeds" and creates its run directory
        (tmp_path / "r" / "x").mkdir(parents=True)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert run_experiment(cfg, only="benchmark", name="x", data=["b.csv"], limit=3) == 0
    recorded = yaml.safe_load((tmp_path / "r" / "x" / "experiment.yaml").read_text())
    assert recorded["name"] == "x" and recorded["data"] == ["b.csv"] and recorded["limit"] == 3
    assert recorded["source"] == str(cfg)

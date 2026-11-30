import json

from fastllm.evaluation.tracking import SAFE_ENV_VARS, RunTracker, make_run_dir, safe_environment


def test_secrets_never_recorded(monkeypatch, tmp_path):
    monkeypatch.setenv("WANDB_API_KEY", "wandb-secret-value")
    monkeypatch.setenv("HF_TOKEN", "hf-secret-value")
    monkeypatch.setenv("SEED", "42")
    run_dir = make_run_dir(tmp_path, "run")
    RunTracker(run_dir, {"pipeline": "x"})
    blob = (run_dir / "config.json").read_text() + (run_dir / "environment.json").read_text()
    assert "secret-value" not in blob
    recorded = json.loads((run_dir / "environment.json").read_text())["env"]
    assert recorded["SEED"] == "42"
    assert set(recorded) <= set(SAFE_ENV_VARS)


def test_secret_looking_names_dropped_even_if_allowlisted():
    env = {"SEED": "1", "MY_API_KEY": "x", "JUDGE_TOKEN": "y"}
    assert safe_environment(env, allow=("SEED", "MY_API_KEY", "JUDGE_TOKEN")) == {"SEED": "1"}


def test_run_dirs_never_overwrite(tmp_path):
    a = make_run_dir(tmp_path, "same name")
    b = make_run_dir(tmp_path, "same name")
    assert a != b and a.name == "same-name" and b.name == "same-name_1"


def test_environment_records_usable_cpus_and_load():
    from fastllm.evaluation.tracking import environment_snapshot

    hw = environment_snapshot()["hardware"]
    assert hw["usable_cpus"] >= 1 and "load_average" in hw

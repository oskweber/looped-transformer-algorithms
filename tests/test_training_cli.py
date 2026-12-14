"""Exercise epoch-boundary resume against uninterrupted CPU training."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sssp_data import generate_examples  # noqa: E402


@pytest.mark.parametrize("ff_activation", ["relu", "swiglu"])
def test_resume_matches_uninterrupted_training(tmp_path, ff_activation):
    root = Path(__file__).resolve().parents[1]
    data = tmp_path / "data"
    data.mkdir()
    for i, split in enumerate(("train", "val", "test", "test_ood")):
        torch.save(generate_examples(4, 3, 5, [0.4], seed=i), data / f"{split}.pt")

    def run(out, epochs, *extra, check=True):
        return subprocess.run(
            [sys.executable, str(root / "scripts/train_fprm.py"),
             "--data", str(data), "--out", str(out), "--epochs", str(epochs),
             "--device", "cpu", "--batch-size", "2", "--dim", "8",
             "--pair-dim", "4", "--num-heads", "2", "--num-layers", "1",
             "--ff-activation", ff_activation,
             "--max-iter", "2", "--n-backwards", "1",
             "--lr-scheduler", "plateau", "--lr-patience", "0", *map(str, extra)],
            cwd=root, env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
            capture_output=True, text=True, check=check,
        )

    full, resumed = tmp_path / "full", tmp_path / "resumed"
    run(full, 2)
    run(resumed, 1)
    checkpoint = resumed / "last.pt"
    # Saved architecture must win over a conflicting CLI value.
    result = run(resumed, 2, "--resume", checkpoint, "--dim", "16")
    assert "epoch=2 loss=" in result.stdout and "epoch=1 loss=" not in result.stdout
    assert "test_ood:" in result.stdout
    expected = torch.load(full / "last.pt", weights_only=False)
    actual = torch.load(checkpoint, weights_only=False)
    assert actual["epoch"] == 2
    assert actual["scheduler"] == expected["scheduler"]
    assert actual["optimizer"]["param_groups"] == expected["optimizer"]["param_groups"]
    for name in expected["model"]:
        torch.testing.assert_close(actual["model"][name], expected["model"][name], rtol=0, atol=0)
    metadata = json.loads((resumed / "run.json").read_text())
    assert metadata["config"]["dim"] == 8
    rows = [json.loads(line) for line in (resumed / "metrics.jsonl").read_text().splitlines()]
    assert [row["epoch"] for row in rows if "val" in row] == [1, 2]
    assert all(row["train_seconds"] > 0 and row["val_seconds"] > 0 for row in rows if "val" in row)
    timings = [json.loads(line) for line in (resumed / "timing.jsonl").read_text().splitlines()]
    assert [(row["start_epoch"], row["end_epoch"]) for row in timings] == [(1, 1), (2, 2)]
    assert all(row["total_seconds"] >= row["training_seconds"] + row["validation_seconds"] > 0
               for row in timings)
    for out in (full, resumed):
        best = torch.load(out / "best.pt", weights_only=False)
        history = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
        epochs = [row for row in history if "val_metrics" in row]
        winner = max(epochs, key=lambda row: (row["val_metrics"]["graph_acc"], row["val_metrics"]["pred_acc"]))
        assert best["epoch"] == winner["epoch"]
        assert all(row["checkpoint"] == "best.pt" for row in history if "split" in row)
    # Standalone evaluation sweeps budgets without modifying the checkpoint.
    original_bytes = checkpoint.read_bytes()
    results = tmp_path / "iterations.json"
    evaluation = subprocess.run(
        [sys.executable, str(root / "scripts/evaluate_fprm.py"), "--checkpoint", str(checkpoint),
         "--data", str(data), "--device", "cpu", "--max-iters", "2", "4", "--out", str(results)],
        env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        capture_output=True, text=True, check=True,
    )
    assert "mean_residual=" in evaluation.stdout
    report = json.loads(results.read_text())
    assert report["split"] == "val"
    assert [row["max_iter"] for row in report["results"]] == [2, 4]
    assert all(1 <= row["mean_steps"] <= row["max_iter"] for row in report["results"])
    assert checkpoint.read_bytes() == original_bytes
    analysis_out = tmp_path / "analysis"
    subprocess.run(
        [sys.executable, str(root / "scripts/analyze_errors.py"), "--checkpoint", str(checkpoint),
         "--data", str(data), "--device", "cpu", "--max-iter", "2", "--out", str(analysis_out)],
        env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        capture_output=True, text=True, check=True,
    )
    analysis = json.loads((analysis_out / "summary.json").read_text())
    graph_rows = [json.loads(line) for line in (analysis_out / "graphs.jsonl").read_text().splitlines()]
    assert analysis["overall"]["graphs"] == 4 and len(graph_rows) == 4
    assert analysis["overall"]["graph_acc"] == report["results"][0]["graph_acc"]
    assert abs(analysis["overall"]["pred_acc"] - report["results"][0]["pred_acc"]) < 1e-12
    for key in ("mean_path_excess", "mean_relative_path_excess", "valid_path_rate", "path_targets"):
        assert analysis["overall"][key] == report["results"][0][key]
    assert checkpoint.read_bytes() == original_bytes
    assert run(resumed, 3, check=False).returncode != 0  # protect existing runs
    assert run(resumed, 2, "--resume", checkpoint, check=False).returncode != 0


def test_best_selection_and_final_evaluation(monkeypatch, tmp_path):
    from scripts import train_fprm

    data, out = tmp_path / "data", tmp_path / "run"
    data.mkdir()
    for split in ("train", "val", "test", "test_ood"):
        torch.save(generate_examples(2, 3, 4, [0.4], seed=1), data / f"{split}.pt")
    # Complete-tree accuracy wins first; predecessor accuracy breaks ties.
    scores = iter([(0.8, 0.9), (0.7, 0.99), (0.8, 0.95), (0.8, 0.95)])
    observed = []

    def controlled_evaluate(model, loader, device, max_steps=None):
        observed.append({key: value.detach().clone() for key, value in model.state_dict().items()})
        graph_acc, pred_acc = next(scores, (0.0, 0.0))
        return dict(graph_acc=graph_acc, pred_acc=pred_acc, converged=0.0, mean_steps=2.0,
                    mean_residual=0.1, max_residual=0.2)

    monkeypatch.setattr(train_fprm, "evaluate", controlled_evaluate)
    monkeypatch.setattr(sys, "argv", ["train_fprm.py", "--data", str(data), "--out", str(out),
                                    "--epochs", "4", "--device", "cpu", "--dim", "8",
                                    "--pair-dim", "4", "--num-heads", "2", "--num-layers", "1",
                                    "--max-iter", "2", "--n-backwards", "1",
                                    "--lr-scheduler", "plateau", "--lr-patience", "0"])
    train_fprm.main()
    best = torch.load(out / "best.pt", weights_only=False)
    last = torch.load(out / "last.pt", weights_only=False)
    assert best["epoch"] == 3 and last["epoch"] == 4
    assert last["best_validation"]["epoch"] == 3
    epoch_rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines() if '"val_metrics"' in line]
    assert [row["lr"] for row in epoch_rows] == [0.001, 0.001, 0.0005, 0.00025]
    assert last["optimizer"]["param_groups"][0]["lr"] == 0.000125
    for name, weights in best["model"].items():
        torch.testing.assert_close(weights, observed[2][name], rtol=0, atol=0)
        for final_evaluation in observed[4:]:
            torch.testing.assert_close(weights, final_evaluation[name], rtol=0, atol=0)

    # Resume into a new run and retain the earlier best checkpoint on a tie.
    observed.clear()
    scores = iter([(0.8, 0.95), (0.8, 0.95), (0.8, 0.95)])
    continued = tmp_path / "continued"
    monkeypatch.setattr(sys, "argv", ["train_fprm.py", "--data", str(data), "--out", str(continued),
                                    "--resume", str(out / "last.pt"), "--epochs", "5", "--device", "cpu"])
    train_fprm.main()
    continued_best = torch.load(continued / "best.pt", weights_only=False)
    assert continued_best["epoch"] == 3
    assert torch.load(continued / "last.pt", weights_only=False)["epoch"] == 5
    for name, weights in best["model"].items():
        torch.testing.assert_close(weights, continued_best["model"][name], rtol=0, atol=0)


@pytest.fixture
def cluster_job(tmp_path):
    """Exercise the real Bash dispatcher with mocked cluster/CUDA commands."""
    root = Path(__file__).resolve().parents[1]
    (tmp_path / "logs").mkdir()
    binary = tmp_path / "bin"
    binary.mkdir()
    modules = tmp_path / "modules.sh"
    modules.write_text("module() { :; }\n")
    nvidia = binary / "nvidia-smi"
    nvidia.write_text("#!/bin/sh\nexit 0\n")
    nvidia.chmod(0o755)
    interpreter = binary / "python"
    interpreter.write_text("#!" + sys.executable + "\n" + '''import json
import os
from pathlib import Path
import sys

args = sys.argv[1:]
if args and args[0] == "-u":
    args = args[1:]
with Path(os.environ["CALL_LOG"]).open("a") as output:
    output.write(json.dumps(args) + "\\n")
if args[0] == "-c":
    sys.exit(0)  # mock CUDA availability
if args[0] == "-":
    sys.argv = args
    exec(sys.stdin.read())  # execute the actual dataset validator
    sys.exit(0)
name = Path(args[0]).name
if name == os.environ.get("FAIL_TASK"):
    sys.exit(17)
def option(key):
    return [args[i + 1] for i in range(len(args) - 1) if args[i] == key][-1]
out = Path(option("--out"))
if name == "make_dataset.py":
    out.mkdir(parents=True)
    config = dict(num=int(option("--num")), num_eval=int(option("--num-eval")),
                  n_min=8, n_max=16, ood_n_min=20, ood_n_max=24,
                  seed=int(option("--seed")), family="er", undirected=False, p=[0.1, 0.2, 0.3])
    (out / "config.json").write_text(json.dumps(config))
    for split in ("train", "val", "test", "test_ood"):
        (out / (split + ".pt")).write_bytes(b"mock dataset")
elif name == "evaluate_fprm.py":
    out.parent.mkdir(parents=True)
    out.write_text("{}")
else:
    out.mkdir(parents=True)  # training/analysis need an absent output folder
''')
    interpreter.chmod(0o755)
    call_log = tmp_path / "calls.jsonl"
    job_number = 100

    def run(*args, **overrides):
        nonlocal job_number
        job_number += 1
        call_log.write_text("")
        env = {**os.environ, "PATH": str(binary) + os.pathsep + os.environ["PATH"],
               "PYTHON": str(interpreter), "MODULE_INIT": str(modules), "CALL_LOG": str(call_log),
               "TEAM_DIR": str(tmp_path / "team"), "SLURM_SUBMIT_DIR": str(tmp_path),
               "SLURM_JOB_ID": str(job_number), "SLURM_JOB_NAME": "sssp", "SLURM_CPUS_PER_TASK": "3"}
        for key in ("DATA_DIR", "OUT_DIR", "CHECKPOINT", "TRAIN_GRAPHS", "EVAL_GRAPHS", "DATA_SEED"):
            env.pop(key, None)
        env.update(overrides)
        result = subprocess.run(["bash", str(root / "scripts/cluster.sbatch"), *args],
                                env=env, capture_output=True, text=True)
        calls = [json.loads(line) for line in call_log.read_text().splitlines()]
        return result, calls

    return run, tmp_path


def test_cluster_training_defaults_dataset_reuse_and_overrides(cluster_job):
    run, root = cluster_job
    result, calls = run("train", "--seed", "3", "--epochs", "2")
    assert result.returncode == 0, result.stderr
    training = next(args for args in calls if args[0] == "scripts/train_fprm.py")
    assert training[-4:] == ["--seed", "3", "--epochs", "2"]
    for key, value in (("--dim", "32"), ("--pair-dim", "8"), ("--max-iter", "16"),
                       ("--eval-max-iter", "16"), ("--lr-scheduler", "plateau")):
        assert training[training.index(key) + 1] == value
    assert any(args[0] == "scripts/make_dataset.py" for args in calls)
    assert "task=train" in result.stdout and "exit_code=0" in result.stdout
    assert (root / "logs/sssp-101.timing").is_file()
    result, calls = run("train", "--lr-scheduler", "none")
    assert result.returncode == 0, result.stderr
    assert not any(args[0] == "scripts/make_dataset.py" for args in calls)


@pytest.mark.parametrize("task,script,budget_flag", [
    ("evaluate", "evaluate_fprm.py", "--max-iters"),
    ("analyze", "analyze_errors.py", "--max-iter"),
])
def test_cluster_analysis_dispatch_preserves_arguments(cluster_job, task, script, budget_flag):
    run, root = cluster_job
    checkpoint = root / "checkpoint with spaces.pt"
    result, calls = run(task, "--checkpoint", str(checkpoint), budget_flag, "16")
    assert result.returncode == 0, result.stderr
    command = next(args for args in calls if args[0] == "scripts/" + script)
    assert command[-4:] == ["--checkpoint", str(checkpoint), budget_flag, "16"]
    assert not any(args[0] == "scripts/make_dataset.py" for args in calls)
    assert f"task={task}" in result.stdout and "exit_code=0" in result.stdout


def test_cluster_rejects_wrong_or_incomplete_dataset(cluster_job):
    run, root = cluster_job
    assert run("train")[0].returncode == 0
    config_path = root / "team/datasets/er_5000_eval1000_8-16_seed0/config.json"
    config = json.loads(config_path.read_text())
    config["num_eval"] = 64
    config_path.write_text(json.dumps(config))
    result, calls = run("train")
    assert result.returncode != 0 and "Dataset mismatch" in result.stderr
    assert not any(args[0] == "scripts/train_fprm.py" for args in calls)
    assert json.loads(config_path.read_text())["num_eval"] == 64
    empty = root / "incomplete"
    empty.mkdir()
    result, calls = run("train", DATA_DIR=str(empty))
    assert result.returncode != 0 and "Missing" in result.stderr
    assert not list(empty.iterdir())


def test_cluster_preserves_failure_status_in_timing(cluster_job):
    run, root = cluster_job
    result, _ = run("evaluate", FAIL_TASK="evaluate_fprm.py")
    assert result.returncode == 17
    assert "exit_code=17" in (root / "logs/sssp-101.timing").read_text()


def test_cluster_help_and_unknown_task_require_no_slurm():
    script = Path(__file__).resolve().parents[1] / "scripts/cluster.sbatch"
    result = subprocess.run(["bash", str(script), "--help"], capture_output=True, text=True)
    assert result.returncode == 0 and not result.stderr
    assert all(task in result.stdout for task in ("train", "evaluate", "analyze"))
    result = subprocess.run(["bash", str(script), "unknown"], capture_output=True, text=True)
    assert result.returncode == 2 and "Unknown task" in result.stderr


def test_warmup_cosine_schedule():
    from scripts.train_fprm import warmup_cosine

    factor = warmup_cosine(total_steps=10, warmup_steps=2, min_ratio=0.1)
    assert [factor(0), factor(1)] == [0.5, 1.0]
    assert factor(2) == 1.0
    values = [factor(step) for step in range(2, 11)]
    assert all(a >= b for a, b in zip(values, values[1:]))
    assert abs(factor(10) - 0.1) < 1e-12 and abs(factor(50) - 0.1) < 1e-12


def test_improved_recipe_resumes_exactly(tmp_path):
    """Cosine LR, EMA, fresh graphs and loop jitter: resume matches an uninterrupted run."""
    root = Path(__file__).resolve().parents[1]
    data = tmp_path / "data"
    data.mkdir()
    for i, split in enumerate(("train", "val", "test", "test_ood")):
        torch.save(generate_examples(4, 3, 5, [0.4], seed=i), data / f"{split}.pt")

    def run(out, epochs, *extra):
        return subprocess.run(
            [sys.executable, str(root / "scripts/train_fprm.py"),
             "--data", str(data), "--out", str(out), "--epochs", str(epochs),
             "--device", "cpu", "--batch-size", "2", "--dim", "8",
             "--pair-dim", "4", "--num-heads", "2", "--num-layers", "1",
             "--max-iter", "4", "--n-backwards", "1", "--lr-scheduler", "cosine",
             "--ema", "0.9", "--iter-jitter", "2", "--fresh-train",
             "--graphs-per-epoch", "6", "--train-n-min", "3", "--train-n-max", "7",
             "--schedule-epochs", "3", *map(str, extra)],
            cwd=root, env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
            capture_output=True, text=True, check=True,
        )

    full, resumed = tmp_path / "full", tmp_path / "resumed"
    run(full, 3)
    run(resumed, 1)
    run(resumed, 3, "--resume", resumed / "last.pt")
    expected = torch.load(full / "last.pt", weights_only=False)
    actual = torch.load(resumed / "last.pt", weights_only=False)
    assert actual["scheduler"]["last_epoch"] == expected["scheduler"]["last_epoch"] == 9
    # Warmup then decay towards min-lr over 3 epochs x 3 batches.
    assert actual["optimizer"]["param_groups"][0]["lr"] < 1e-3
    for key in ("model", "ema"):
        for name in expected[key]:
            torch.testing.assert_close(actual[key][name], expected[key][name], rtol=0, atol=0)
    best = torch.load(full / "best.pt", weights_only=False)
    # best.pt serves the evaluated EMA weights under "model".
    for name in best["ema"]:
        torch.testing.assert_close(best["model"][name], best["ema"][name], rtol=0, atol=0)
    run_args = json.loads((full / "run.json").read_text())["args"]
    assert (run_args["train_n_min"], run_args["train_n_max"], run_args["graphs_per_epoch"]) == (3, 7, 6)


def test_cosine_warm_restart_and_its_resume(tmp_path):
    """--restart-lr starts a new warmup + cosine after resume; resuming the restarted run is exact."""
    root = Path(__file__).resolve().parents[1]
    data = tmp_path / "data"
    data.mkdir()
    for i, split in enumerate(("train", "val", "test", "test_ood")):
        torch.save(generate_examples(4, 3, 5, [0.4], seed=i), data / f"{split}.pt")

    def run(out, epochs, *extra, check=True):
        return subprocess.run(
            [sys.executable, str(root / "scripts/train_fprm.py"),
             "--data", str(data), "--out", str(out), "--epochs", str(epochs),
             "--device", "cpu", "--batch-size", "2", "--dim", "8", "--pair-dim", "4",
             "--num-heads", "2", "--num-layers", "1", "--max-iter", "4", "--n-backwards", "1",
             "--lr-scheduler", "cosine", "--ema", "0.9", "--probe-every", "0", *map(str, extra)],
            cwd=root, env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
            capture_output=True, text=True, check=check,
        )

    base, full, split = tmp_path / "base", tmp_path / "full", tmp_path / "split"
    run(base, 1)
    assert run(tmp_path / "bad", 2, "--restart-lr", "1e-3", check=False).returncode != 0  # needs --resume
    result = run(full, 3, "--resume", base / "last.pt", "--restart-lr", "5e-4")
    assert "warm restart: lr 0.0005 -> 1e-05 over epochs 2-3" in result.stdout
    run(split, 2, "--resume", base / "last.pt", "--restart-lr", "5e-4", "--schedule-epochs", "3")
    run(split, 3, "--resume", split / "last.pt", "--save-every", "1")  # restart span is restored
    assert sorted(path.name for path in split.glob("epoch_*.pt")) == ["epoch_003.pt"]
    snapshot = torch.load(split / "epoch_003.pt", weights_only=False)
    assert snapshot["epoch"] == 3
    for name in snapshot["ema"]:  # evaluated (EMA) weights under "model", like best.pt
        torch.testing.assert_close(snapshot["model"][name], snapshot["ema"][name], rtol=0, atol=0)
    expected = torch.load(full / "last.pt", weights_only=False)
    actual = torch.load(split / "last.pt", weights_only=False)
    assert expected["scheduler"]["base_lrs"] == [5e-4, 5e-4]
    assert actual["scheduler"]["last_epoch"] == expected["scheduler"]["last_epoch"]
    assert abs(expected["optimizer"]["param_groups"][0]["lr"] - 1e-5) < 1e-12  # decayed to min-lr
    for key in ("model", "ema"):
        for name in expected[key]:
            torch.testing.assert_close(actual[key][name], expected[key][name], rtol=0, atol=0)

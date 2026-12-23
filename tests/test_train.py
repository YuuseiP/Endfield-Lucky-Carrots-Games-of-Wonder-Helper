import json
import signal

import numpy as np
import pytest

torch = pytest.importorskip("torch")       # only training needs it

from wb import ppo as train

SMALL = ["--games", "12", "--warm", "12", "--eval-games", "8", "--eval-every", "2", "--batch", "64", "--workers", "0",
         "--device", "cpu", "--patience", "0"]


def run(out, iters, *more):
    return train.main(["--out", str(out), "--iters", str(iters), *SMALL, *more])


def log(out):
    rows = [json.loads(x) for x in (out / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    return [{k: v for k, v in r.items() if not k.endswith("sec")} for r in rows]


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, (np.ndarray, torch.Tensor)):
        return np.array_equal(np.asarray(a), np.asarray(b))
    return a == b


def ckpt(out):
    c = torch.load(out / "checkpoint.pt", weights_only=False)
    c.pop("args")
    return c


def test_resumed_run_equals_uninterrupted_run(tmp_path):
    run(tmp_path / "a", 4)
    run(tmp_path / "b", 2)
    run(tmp_path / "b", 4, "--resume")
    assert log(tmp_path / "a") == log(tmp_path / "b") and len(log(tmp_path / "a")) == 5
    a, b = ckpt(tmp_path / "a"), ckpt(tmp_path / "b")
    for k in a:  # model, optimizer, random state, league, counters
        assert same(a[k], b[k]), k
    assert len(a["league"]) == 2


def test_ctrl_c_finishes_the_iteration_saves_and_can_continue(tmp_path, monkeypatch):
    real = train.ppo_update

    def interrupted(net, opt, batch, args, dev, it):
        if it == 2:
            signal.raise_signal(signal.SIGINT)
        return real(net, opt, batch, args, dev, it)

    monkeypatch.setattr(train, "ppo_update", interrupted)
    assert run(tmp_path / "a", 4)["iter"] == 2
    monkeypatch.setattr(train, "ppo_update", real)
    run(tmp_path / "a", 4, "--resume")
    run(tmp_path / "b", 4)
    assert log(tmp_path / "a") == log(tmp_path / "b")


def test_a_failed_write_keeps_the_previous_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint.pt"
    train.save_atomic({"iter": 1}, path)

    def broken(obj, f):
        f.write(b"half")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", broken)
    with pytest.raises(OSError):
        train.save_atomic({"iter": 2}, path)
    assert torch.load(path)["iter"] == 1


def test_existing_weights_are_never_overwritten(tmp_path):
    (tmp_path / "best.pt").write_bytes(b"old")
    with pytest.raises(SystemExit):
        run(tmp_path, 1)
    assert (tmp_path / "best.pt").read_bytes() == b"old"


@pytest.mark.parametrize("source", ["best.pt", "checkpoint.pt"])
def test_a_new_run_can_start_from_older_weights(tmp_path, source):
    run(tmp_path / "a", 0)
    run(tmp_path / "b", 0, "--init", str(tmp_path / "a" / source))
    a, b = ckpt(tmp_path / "a"), ckpt(tmp_path / "b")
    assert same(a["model"], b["model"]) and b["iter"] == 0 and b["best"] == a["best"]
    assert "imitation" not in log(tmp_path / "b")[0]
    run(tmp_path / "b", 1, "--init", str(tmp_path / "a" / source), "--resume")  # the same command goes on
    assert [r["iter"] for r in log(tmp_path / "b")] == [0, 1]


@pytest.mark.parametrize("name", ["ppo4", "ppo5"])
def test_weights_are_read_the_same_without_torch(name, monkeypatch):
    from pathlib import Path
    from wb import rl
    path = Path(rl.__file__).resolve().parents[1] / "runs" / name / "best.pt"
    with monkeypatch.context() as m:
        m.setattr(torch, "load", None)
        ours = rl.read_weights(path)
    theirs = torch.load(path, map_location="cpu", weights_only=False)
    assert ours.keys() == theirs.keys() and ours["features"] == theirs["features"]
    assert ours["model"].keys() == theirs["model"].keys()
    for k, v in theirs["model"].items():
        assert np.array_equal(ours["model"][k], v) and ours["model"][k].dtype == v.dtype

"""AWR publication, inverse batches and agreement between hosts."""

import json
import shutil
import threading
import time
from http.client import HTTPConnection
from urllib.parse import urlencode

import numpy as np
import pytest
import torch

from nsl_robot.services import Infer, Train
from test_services import post, running
from test_smolvla import checkpoint, setup_config  # noqa: F401
from test_unisteer import rollout


def get(port, path, code=200):
    conn = HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", path)
        reply = conn.getresponse()
        result = json.loads(reply.read())
        assert reply.status == code, result
        return result
    finally:
        conn.close()


def status(port, rid):
    return get(port, "/rollout_status?" + urlencode({"request_id": rid}))


def wait(port, rid):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        result = status(port, rid)
        if result["status"] in ("failed", "completed"):
            return result
        time.sleep(0.02)
    pytest.fail("No terminal round status")


def test_publish_after_training(checkpoint, tmp_path, monkeypatch):  # noqa: F811
    from nsl_robot.rounds import update_round

    cfg = setup_config("awr", tmp_path)
    train = Train(cfg, tmp_path / "train")
    root = tmp_path / "logs"
    rollout(root / "mixed")
    started, resume = threading.Event(), threading.Event()

    def pause(*args):
        started.set()
        assert resume.wait(5)
        return update_round(*args)

    monkeypatch.setattr("nsl_robot.services.update_round", pause)
    rid = "round #1"
    body = json.dumps({"trajectory_dir": "mixed", "request_id": rid})
    with running(train) as remote:
        infer = Infer(cfg, root, remote)
        with running(infer) as port:
            try:
                assert status(port, rid)["status"] == "unknown"
                assert post(port, "/rollout_complete", body, 202)["status"] == "accepted"
                assert started.wait(5)
                assert status(port, rid)["status"] == "training"
                assert get(remote, "/status")["busy"]
                assert get(port, "/dsrl_actor_status")["actor"]["update_step"] == 0
                assert post(port, "/rollout_complete", body, 202)["request_id"] == rid
                other = body.replace("#1", "#2")
                assert "busy" in post(port, "/rollout_complete", other, 409)["error"]
            finally:
                resume.set()
            result = wait(port, rid)
            assert result["status"] == "completed"
            assert result["publication"] == {"status": "ok", "policy_version": infer.revision}
            assert result["step"] == train.trainer.update_step == infer.trainer.update_step > 0
            assert get(port, "/actor_status")["actor"]["update_step"] == result["step"]
            for x, y in zip(infer.trainer.actor.parameters(), train.trainer.actor.parameters()):
                torch.testing.assert_close(x, y, rtol=0, atol=0)
            post(port, "/rollout_complete", body, 202)
            assert wait(port, rid) == result
        restored = Train(cfg, tmp_path / "train")
        with running(restored) as new_remote:
            with running(Infer(cfg, root, new_remote)) as new_port:
                assert status(new_port, rid)["publication"] == result["publication"]


def test_async_failure_retry(checkpoint, tmp_path, monkeypatch):  # noqa: F811
    cfg = setup_config("awr", tmp_path)
    train = Train(cfg, tmp_path / "train")
    root = tmp_path / "logs"
    rollout(root / "mixed")
    request = json.dumps({"trajectory_dir": "mixed", "request_id": "retry"})
    with running(train) as remote:
        with running(Infer(cfg, root, remote)) as port:

            def fail(*args):
                raise RuntimeError("update failed")

            with monkeypatch.context() as patch:
                patch.setattr("nsl_robot.services.update_round", fail)
                post(port, "/rollout_complete", request, 202)
                result = wait(port, "retry")
                assert result["status"] == "failed" and "update failed" in result["error"]
                assert train.state["episodes"] == []
            post(port, "/rollout_complete", request, 202)
            assert wait(port, "retry")["step"] > 0


def test_inverse_across_segments(checkpoint, tmp_path, monkeypatch):  # noqa: F811
    from nsl_robot.inverse.pipeline import infer_actor_target_entries_from_tensor_views as invert
    from nsl_robot.rounds import human_episode

    cfg = setup_config("awr", tmp_path)
    cfg.dsrl_inverse_sft.sample_batch_size = 3
    train = Train(cfg, tmp_path / "train")
    root = tmp_path / "logs"
    path = rollout(root / "mixed", [0, 1, 1, 1, 1, 0, 1, 1, 1, 1], [0, 5])
    np.save(path / "action.npy", np.arange(70, dtype=np.float32).reshape(10, 7) / 100)
    batches = []

    def trace(**kwargs):
        batches.append(len(kwargs["tensor_views"]))
        return invert(**kwargs)

    with running(train) as remote:
        infer = Infer(cfg, root, remote)
        expected = [
            human_episode(cfg, infer.agent, train.trainer, path, span=span)
            for span in [(1, 5), (6, 10)]
        ]
        monkeypatch.setattr(
            "nsl_robot.inverse.pipeline.infer_actor_target_entries_from_tensor_views", trace
        )
        infer.complete({"trajectory_dir": "mixed", "request_id": "batch"})
    assert batches == [3, 1]
    human = train.trainer.replay_buffer.success_buffer.episodes
    for actual, reference in zip(human, expected, strict=True):
        assert [t.reward for t in actual] == [0, 1]
        for t, step in zip(actual, reference["steps"], strict=True):
            np.testing.assert_allclose(t.noise_action, step["noise_action"], atol=1e-5)


def test_assets_by_content(checkpoint, tmp_path):  # noqa: F811
    local = setup_config("awr", tmp_path)
    copy = tmp_path / "remote"
    shutil.copytree(tmp_path / "pretrained", copy / "pretrained")
    stats = copy / "dataset_statistics_train.json"
    shutil.copy(tmp_path / stats.name, stats)
    cfg = setup_config("awr", copy)
    with running(Train(cfg, tmp_path / "train")) as port:
        Infer(local, tmp_path, port)
    data = json.loads(stats.read_text())
    data["action"]["std"][0] += 0.25
    stats.write_text(json.dumps(data))
    with running(Train(cfg, tmp_path / "other")) as port:
        with pytest.raises(ValueError, match="statistics"):
            Infer(local, tmp_path, port)
    shutil.copy(tmp_path / stats.name, stats)
    with (copy / "pretrained/model.safetensors").open("ab") as stream:
        stream.write(b"x")
    with running(Train(cfg, tmp_path / "changed")) as port:
        with pytest.raises(ValueError, match="weights"):
            Infer(local, tmp_path, port)


def test_recover_in_flight_publication(checkpoint, tmp_path, monkeypatch):  # noqa: F811
    from nsl_robot.rounds import update_round

    cfg = setup_config("awr", tmp_path)
    train = Train(cfg, tmp_path / "train")
    root = tmp_path / "logs"
    rollout(root / "mixed")
    resume = threading.Event()

    def pause(*args):
        assert resume.wait(10)
        return update_round(*args)

    monkeypatch.setattr("nsl_robot.services.update_round", pause)
    with running(train) as remote:
        infer = Infer(cfg, root, remote)
        infer.complete({"trajectory_dir": "mixed", "request_id": "r1", "wait": False})
        try:
            restarted = Infer(cfg, root, remote)
            assert restarted.revision == infer.revision
        finally:
            resume.set()
        with running(restarted) as port:
            result = wait(port, "r1")
            assert result["publication"]["policy_version"] == train.state["revision"]
            assert restarted.trainer.update_step == train.trainer.update_step > 0


def test_assets_change_before_first_inversion(checkpoint, tmp_path):  # noqa: F811
    cfg = setup_config("awr", tmp_path)
    train = Train(cfg, tmp_path / "train")
    root = tmp_path / "logs"
    rollout(root / "mixed")
    with running(train) as remote:
        infer = Infer(cfg, root, remote)
        stats = tmp_path / "dataset_statistics_train.json"
        data = json.loads(stats.read_text())
        data["proprio"]["mean"][0] += 0.1
        stats.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="statistics"):
            infer.complete({"trajectory_dir": "mixed", "request_id": "r1"})
        assert train.state["episodes"] == []
        assert train.agent is None


def test_offline_batches_takeovers_and_demos(checkpoint, tmp_path, monkeypatch):  # noqa: F811
    import train

    from nsl_robot.inverse.pipeline import infer_actor_target_entries_from_tensor_views as invert
    from nsl_robot.rounds import make_trainer

    cfg = setup_config("awr", tmp_path)
    cfg.dsrl_inverse_sft.sample_batch_size = 3
    mixed = rollout(tmp_path / "mixed", [0, 1, 1, 1, 1], [0])
    demo = rollout(tmp_path / "manual", [1] * 4, [])
    output = tmp_path / "round.pt"
    batches = []

    def trace(**kwargs):
        batches.append(len(kwargs["tensor_views"]))
        return invert(**kwargs)

    monkeypatch.setattr("train.load_config", lambda parser, args: cfg)
    monkeypatch.setattr("nsl_robot.inverse.pipeline.infer_actor_target_entries_from_tensor_views", trace)
    train.main(
        [
            "awr",
            "--episodes",
            str(mixed),
            "--human",
            str(demo),
            "--round-id",
            "r1",
            "--output",
            str(output),
        ]
    )
    assert batches == [3, 1]
    replay = make_trainer(cfg, output).replay_buffer
    assert len(replay.failure_buffer) == 1
    assert [[t.reward for t in ep] for ep in replay.success_buffer.episodes] == [[0, 1], [0, 1]]
    (demo / "meta.json").write_text(json.dumps({"success": False, "task": "test"}))
    with pytest.raises(ValueError, match="successful"):
        train.main(
            ["awr", "--human", str(demo), "--round-id", "bad", "--output", str(tmp_path / "bad.pt")]
        )

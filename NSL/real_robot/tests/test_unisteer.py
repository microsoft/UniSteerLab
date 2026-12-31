"""Exercise the original collector file layout and protocol."""

import io
import json
from http.client import HTTPConnection

import msgpack
import numpy as np
import pytest
import torch
from PIL import Image

from nsl_robot.dataset.trajectory import load_traj_image_sequence
from nsl_robot.rounds import load_episode, make_trainer, update_round
from nsl_robot.services import Infer, Train
from test_services import post, running
from test_smolvla import checkpoint, observation, setup_config  # noqa: F401


def rollout(path, flags=(0, 0, 1, 1, 0, 0), decisions=(0, 4), success=True):
    path.mkdir(parents=True, exist_ok=True)
    frames = len(flags)
    np.save(path / "is_human.npy", np.asarray(flags))
    np.save(path / "action.npy", np.ones((frames, 7), np.float32))
    np.save(path / "proprio.npy", np.ones((frames, 7), np.float32))
    (path / "meta.json").write_text(json.dumps(dict(success=success, task="test")))
    for name in ("primary", "wrist"):
        images = np.zeros((frames, 64, 64, 3), np.uint8)
        images[:] = np.arange(frames)[:, None, None, None]
        np.save(path / f"{name}.npy", images)
    if decisions:
        steps = [dict(step_index=i, state=[1.0] * 39, noise_action=[0.0] * 32) for i in decisions]
        write_sidecar(path, steps)
    return path


def write_sidecar(path, steps):
    data = dict(
        request_id=path.name,
        task_description="test",
        steps=steps,
        decision_indices=[step["step_index"] for step in steps],
    )
    (path / "unisteer_episode.msgpack").write_bytes(msgpack.packb(data))


def test_convert_and_load(tmp_path):
    from nsl_robot.tool.prepare_data import prepare_data

    path = rollout(tmp_path / "demo", (1, 1, 1), ())
    (path / "primary.npy").unlink()
    frames = path / "images/primary_image_crop"
    frames.mkdir(parents=True)
    for i in (10, 2, 1):
        Image.new("RGB", (64, 64), (i, i, i)).save(frames / f"{i}.jpg")
    primary = load_traj_image_sequence(path, "primary")
    assert primary[:, 0, 0, 0].tolist() == [1, 2, 10]
    assert load_traj_image_sequence(path, "wrist").shape == (3, 3, 64, 64)
    assert prepare_data(tmp_path)["converted_arrays"] == 0
    assert np.load(path / "wrist.npy").shape == (3, 64, 64, 3)


def test_preserve_legacy_records(tmp_path):
    from nsl_robot.rounds import load_episodes

    path = rollout(tmp_path / "demo")
    episodes = load_episodes(path)
    assert [e["success"] for e in episodes] == [False, True]
    assert len(set(e["episode_id"] for e in episodes)) == 2
    assert [e["steps"][0]["observation"]["pixels"][0, 0, 0] for e in episodes] == [0, 4]
    assert all(len(ep["steps"]) == 1 for ep in episodes)
    with pytest.raises(ValueError, match="multiple|mixed"):
        load_episode(path)
    np.save(path / "is_human.npy", np.zeros(6, bool))
    assert load_episode(path)["episode_id"] == "demo"
    assert len(load_episode(path)["steps"]) == 2
    with pytest.raises(ValueError, match="receipts"):
        update_round(make_trainer(setup_config("ppo", tmp_path)), "old", [load_episode(path)])


@pytest.mark.parametrize(
    "mask", [[1, 0], [0, 2, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1], [0, 1, 0, 0, 0, 0]]
)
def test_invalid_ownership(tmp_path, mask):
    from nsl_robot.rounds import load_episodes

    path = rollout(tmp_path / "bad")
    np.save(path / "is_human.npy", mask)
    with pytest.raises(ValueError):
        load_episodes(path)


def test_pure_human_mask(checkpoint, tmp_path):  # noqa: F811
    from nsl_robot.agent.inference_agent import InferenceAgent
    from nsl_robot.rounds import human_episode

    cfg = setup_config("awr", tmp_path)
    path = rollout(tmp_path / "manual", (1, 1, 1, 1), ())
    ep = human_episode(cfg, InferenceAgent(cfg), make_trainer(cfg), path)
    assert ep["source"] == "human" and len(ep["steps"]) == 2


def jpeg(tensor):
    buf = io.BytesIO()
    Image.fromarray(tensor[0].permute(1, 2, 0).numpy()).save(buf, format="JPEG")
    return buf.getvalue()


def legacy_request(i=0):
    frame = observation(i)
    return dict(
        o=jpeg(frame["image"]),
        w=jpeg(frame["image_wrist"]),
        t=frame["task_description"][0],
        s=frame["proprio"].numpy().tobytes(),
    )


def collect_legacy(port, path, flags, indices, success):
    rollout(path, flags, (), success)
    steps = []
    for i in range(len(flags)):
        req = legacy_request(i)
        for camera, key in (("primary", "o"), ("wrist", "w")):
            folder = path / "images" / f"{camera}_image_crop"
            folder.mkdir(exist_ok=True, parents=True)
            (folder / f"{i}.jpg").write_bytes(req[key])
        if i in indices:
            data = post(port, "/act_unisteer", msgpack.packb(req))
            assert len(data["action"]) == 4 * 7 * 4
            assert not data["meta"]["deterministic"]
            steps.append(dict(step_index=i, **data["meta"]))
    for camera in ("primary", "wrist"):
        (path / f"{camera}.npy").unlink()
    write_sidecar(path, steps)


@pytest.mark.parametrize("name", ["awr", "sac", "ppo"])
def test_legacy_client(name, checkpoint, tmp_path):  # noqa: F811
    cfg = setup_config(name, tmp_path)
    learner = Train(cfg, tmp_path / "train")
    root = tmp_path / "logs"
    root.mkdir()
    with running(learner) as remote:
        infer = Infer(cfg, root, remote)
        with running(infer) as port:
            conn = HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request("GET", "/actor_status")
            assert json.loads(conn.getresponse().read())["actor"]["ready"]
            conn.close()
            payload = msgpack.packb(legacy_request())
            assert len(post(port, "/act", payload)) == 4 * 7 * 4
            req = dict(legacy_request(), deterministic=True)
            assert post(port, "/act_unisteer", msgpack.packb(req))["meta"]["deterministic"] is (
                name != "sac"
            )
            folder = root / "round"
            collect_legacy(port, folder / "a", [0, 0, 1, 1, 0, 0], [0, 1, 4, 5], True)
            collect_legacy(port, folder / "b", [0, 0, 1, 1], [0, 1], True)
            body = json.dumps(dict(request_id="r1", trajectory_dir=str(folder), num_trajectories=2))
            reply = post(port, "/submit_rollout", body)
            assert reply["step"] == infer.trainer.update_step > 0
            assert reply == post(port, "/submit_rollout", body)
            for a, b in zip(infer.trainer.actor.parameters(), learner.trainer.actor.parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            if name == "awr":
                replay = learner.trainer.replay_buffer
                assert len(replay.failure_buffer) == 4
                positive = list(replay.success_buffer.episodes)
                assert [[t.source for t in ep] for ep in positive] == [
                    ["model", "model"],
                    ["human"],
                    ["human"],
                ]
                assert [[t.reward for t in ep] for ep in positive] == [[0, 1], [1], [1]]
                assert positive[0][0].returns == pytest.approx(learner.trainer.cfg.gamma)
                assert all(ep[-1].returns == 1 for ep in positive)


def test_sft_takeover_windows(tmp_path):
    from nsl_robot.dataset.dataset import FinetuneDataset

    path = rollout(tmp_path / "mixed", (0, 1, 1, 0, 1, 0), (0, 3, 5))
    (tmp_path / ".unisteer_segments").mkdir()
    rollout(tmp_path / "only_model", (0, 0), (0,))
    from sft import training_config
    from omegaconf import OmegaConf

    data = training_config(OmegaConf.create({}), model="smolvla").data.finetune
    data.data_path = [str(tmp_path)]
    data.action_future_size = 4
    data.min_valid_action = 2
    data.decision_stride = 1
    (meta,) = FinetuneDataset(data, num_workers=0).metadata
    assert meta["traj_dir"] == str(path)
    assert meta["num_steps"] == 3
    assert meta["action_indices"].tolist() == [[1, 2, 2, 2], [4, 4, 4, 4]]
    assert meta["action_mask"].tolist() == [[True, True, False, False], [True, False, False, False]]
    assert meta["image_indices"][:, -1].tolist() == [1, 4]


def test_legacy_hierarchy_and_validation(tmp_path):
    from nsl_robot.rounds import load_episodes

    path = rollout(tmp_path / "day1" / "round" / "trial")
    rollout(tmp_path / ".unisteer_segments" / "trial")
    flags = np.load(path / "is_human.npy")
    np.save(path / "is_human.npy", flags[:, None])
    assert len(load_episodes(tmp_path)) == 2
    (path / "is_human.npy").unlink()
    with pytest.raises(FileNotFoundError, match="is_human"):
        load_episodes(tmp_path)
    np.save(path / "is_human.npy", flags)
    sidecar = path / "unisteer_episode.msgpack"
    obj = msgpack.unpackb(sidecar.read_bytes())
    obj["decision_indices"] = [1, 4]
    sidecar.write_bytes(msgpack.packb(obj))
    with pytest.raises(ValueError, match="indices"):
        load_episodes(path)
    write_sidecar(path, list(reversed(obj["steps"])))
    with pytest.raises(ValueError, match="increasing"):
        load_episodes(path)
    write_sidecar(path, obj["steps"])
    np.save(path / "wrist.npy", np.load(path / "wrist.npy")[:-1])
    with pytest.raises(ValueError, match="align"):
        load_episodes(path)


@pytest.mark.parametrize(
    "flags,decisions,success,reset,expected",
    [
        ("MMHH", (0,), False, False, "FH"),
        ("MMHHMM", (0, 4), False, False, "FHF"),
        ("MMHHMM", (0, 4), True, True, "FHF"),
        ("MMHHMMHHMM", (0, 4, 8), True, False, "FHFHS"),
        ("HHMMHH", (2,), True, False, "HFH"),
        ("HH", (), False, False, ""),
        ("HH", (), True, True, ""),
    ],
)
def test_takeover_outcomes(checkpoint, tmp_path, flags, decisions, success, reset, expected):  # noqa: F811
    from nsl_robot.agent.inference_agent import InferenceAgent
    from nsl_robot.rounds import load_episodes, human_episode

    cfg = setup_config("awr", tmp_path)
    agent, trainer = InferenceAgent(cfg), make_trainer(cfg)
    path = rollout(tmp_path / "trial", [role == "H" for role in flags], decisions)
    (path / "meta.json").write_text(json.dumps(dict(success=success, is_reset=reset, task="test")))

    def invert(folder, span):
        return human_episode(cfg, agent, trainer, folder, span=span)

    episodes = load_episodes(path, human_loader=invert)
    outcomes = {"H": ("human", True), "S": ("model", True), "F": ("model", False)}
    assert [(ep.get("source", "model"), ep["success"]) for ep in episodes] == [
        outcomes[role] for role in expected
    ]
    assert len({ep["episode_id"] for ep in episodes}) == len(expected)
    assert [int(ep["steps"][0]["observation"]["pixels"].flat[0]) for ep in episodes] == [
        2 * i for i in range(len(expected))
    ]
    if episodes:
        update_round(trainer, "r", episodes)
        replay = trainer.replay_buffer
        assert len(replay.failure_buffer) == expected.count("F")
        assert len(replay.success_buffer) == expected.count("H") + expected.count("S")
        assert all(ep[-1].reward == 1.0 for ep in replay.success_buffer.episodes)


def test_reset_at_end_of_human_takeover(checkpoint, tmp_path):  # noqa: F811
    from nsl_robot.agent.inference_agent import InferenceAgent
    from nsl_robot.rounds import human_episode, load_episodes

    cfg = setup_config("awr", tmp_path)
    agent, trainer = InferenceAgent(cfg), make_trainer(cfg)
    path = rollout(tmp_path / "reset", (0, 0, 1, 1), (0,))
    (path / "meta.json").write_text(json.dumps(dict(success=True, is_reset=True, task="test")))
    with pytest.raises(ValueError, match="reset"):
        load_episodes(
            path, human_loader=lambda p, span: human_episode(cfg, agent, trainer, p, span=span)
        )
    assert [ep["success"] for ep in load_episodes(path)] == [False]


def test_unlabeled_controller_is_rejected(tmp_path):
    from nsl_robot.rounds import load_episodes

    path = rollout(tmp_path / "model", (0, 0), ())
    (path / "is_human.npy").unlink()
    with pytest.raises(ValueError, match="sidecar"):
        load_episodes(path)


def test_corrupt_jpegs_do_not_leave_cache(tmp_path):
    path = rollout(tmp_path / "demo", (1, 1), ())
    (path / "primary.npy").unlink()
    folder = path / "images/primary_image_crop"
    folder.mkdir(parents=True)
    Image.new("RGB", (64, 64)).save(folder / "1.jpg")
    with pytest.raises(ValueError, match="frame"):
        load_traj_image_sequence(path, "primary")
    Image.new("RGB", (32, 32)).save(folder / "2.jpg")
    with pytest.raises(ValueError, match="resolution"):
        load_traj_image_sequence(path, "primary")
    assert not (path / "primary.npy").exists()


def test_invalid_ownership_values(tmp_path):
    from nsl_robot.dataset.ownership import load_ownership

    path = rollout(tmp_path / "input")
    assert load_ownership(path).tolist() == [False, False, True, True, False, False]
    np.save(path / "is_human.npy", [0, 0, 2, 2, 0, 0])
    with pytest.raises(ValueError, match="0/1"):
        load_ownership(path)


def test_legacy_submit_validation(checkpoint, tmp_path):  # noqa: F811
    cfg = setup_config("ppo", tmp_path)
    learner = Train(cfg, tmp_path / "train")
    logs = tmp_path / "logs"
    path = rollout(logs / "old", (0, 0), (0, 1))
    body = json.dumps(dict(trajectory_dir="old"))
    with running(learner) as remote:
        infer = Infer(cfg, logs, remote)
        with running(infer) as port:
            assert "receipts" in post(port, "/submit_rollout", body, 400)["error"]
            incomplete = json.dumps(dict(trajectory_dir="old", num_trajectories=2))
            assert "Incomplete" in post(port, "/submit_rollout", incomplete, 400)["error"]
            (path / "primary.npy").unlink()
            (path / "primary.npy").symlink_to(tmp_path / "train" / "current.json")
            assert "symbolic" in post(port, "/submit_rollout", body, 400)["error"]
            assert "trajectory_dir" in post(port, "/submit_rollout", "{}", 400)["error"]
            assert learner.trainer.update_step == 0


def test_single_human_rollout(checkpoint, tmp_path):  # noqa: F811
    cfg = setup_config("awr", tmp_path)
    learner = Train(cfg, tmp_path / "train")
    logs = tmp_path / "logs"
    path = rollout(logs / "correction", (1, 1, 1, 1), ())
    with running(learner) as remote:
        infer = Infer(cfg, logs, remote)
        with running(infer) as port:
            body = json.dumps(dict(trajectory_dir=str(path)))
            result = post(port, "/submit_rollout", body)
            assert result["request_id"] and result["step"] == 0
            assert len(learner.trainer.replay_buffer.success_buffer) == 2
            (path / "meta.json").write_text(json.dumps(dict(success=False)))
            assert "No model decisions" in post(port, "/submit_rollout", body, 400)["error"]


def test_raw_arrays_with_policy_crops(tmp_path):
    path = rollout(tmp_path / "old", (0, 0), (0, 1))
    for camera, value in (("primary", 50), ("wrist", 80)):
        folder = path / "images" / f"{camera}_image_crop"
        folder.mkdir(parents=True)
        for i in range(2):
            Image.new("RGB", (224, 224), (value + i,) * 3).save(folder / f"{i}.jpg")
        np.save(path / f"{camera}.npy", np.zeros((2, 480, 640, 3), np.uint8))
    pixels = load_episode(path)["steps"][1]["observation"]["pixels"]
    assert pixels.shape == (224, 224, 6)
    assert pixels[0, 0].tolist() == [51] * 3 + [81] * 3
    assert np.load(path / "primary.npy").shape == (2, 480, 640, 3)


def test_empty_controller_sidecar_for_human(checkpoint, tmp_path):  # noqa: F811
    from nsl_robot.agent.inference_agent import InferenceAgent
    from nsl_robot.rounds import load_episodes, human_episode

    path = rollout(tmp_path / "old", (1, 1, 1), ())
    (path / "dsrl_episode.msgpack").write_bytes(msgpack.packb(dict(steps=[], decision_indices=[])))
    cfg = setup_config("awr", tmp_path)
    agent, trainer = InferenceAgent(cfg), make_trainer(cfg)

    def invert(directory, span):
        return human_episode(cfg, agent, trainer, directory, span=span)

    (ep,) = load_episodes(path, human_loader=invert)
    assert ep["source"] == "human"
    assert ep["success"]


def test_only_complete_takeovers_override_failure(checkpoint, tmp_path):  # noqa: F811
    from nsl_robot.agent.inference_agent import InferenceAgent
    from nsl_robot.rounds import human_episode

    cfg = setup_config("awr", tmp_path)
    agent, trainer = InferenceAgent(cfg), make_trainer(cfg)
    mixed = rollout(tmp_path / "mixed", success=False)
    pure = rollout(tmp_path / "pure", (1, 1), (), False)
    with pytest.raises(ValueError, match="successful"):
        human_episode(cfg, agent, trainer, pure)
    with pytest.raises(ValueError, match="takeover"):
        human_episode(cfg, agent, trainer, pure, span=(0, 2))
    with pytest.raises(ValueError, match="takeover"):
        human_episode(cfg, agent, trainer, mixed, span=(2, 3))


def test_train_inverts_takeovers_once(checkpoint, tmp_path, monkeypatch):  # noqa: F811
    from nsl_robot.agent.inference_agent import InferenceAgent
    from nsl_robot.rounds import human_episode

    cfg = setup_config("awr", tmp_path)
    learner = Train(cfg, tmp_path / "train")
    logs = tmp_path / "logs"
    path = rollout(logs / "mixed", [0, 1, 1, 1, 1, 0], [0, 5], success=False)
    np.save(path / "action.npy", np.arange(42, dtype=np.float32).reshape(6, 7) / 50)
    expected = human_episode(cfg, InferenceAgent(cfg), learner.trainer, path, span=(1, 5))
    with running(learner) as remote:
        infer = Infer(cfg, logs, remote)
        calls = []
        decode = InferenceAgent.denoise_step_from_prebuilt_context

        def record(agent, **kwargs):
            calls.append(agent)
            return decode(agent, **kwargs)

        monkeypatch.setattr(InferenceAgent, "denoise_step_from_prebuilt_context", record)
        request = {"request_id": "r1", "trajectory_dir": "mixed"}
        result = infer.complete(request)
        assert calls and infer.agent not in calls and len(set(calls)) == 1
        assert learner.state["episodes"] == [f"mixed:seg{i:03d}" for i in range(3)]
        (actual,) = learner.trainer.replay_buffer.success_buffer.episodes
        for step, target in zip(actual, expected["steps"], strict=True):
            assert step.source == "human"
            np.testing.assert_allclose(step.noise_action, target["noise_action"])
        calls.clear()
        assert infer.complete(request) == result
        assert not calls


def test_human_round_requires_train_assets(checkpoint, tmp_path):  # noqa: F811
    cfg = setup_config("awr", tmp_path)
    train_cfg = setup_config("awr", tmp_path)
    train_cfg.data.finetune.stats_data_path = str(tmp_path / "unavailable")
    learner = Train(train_cfg, tmp_path / "train")
    logs = tmp_path / "logs"
    rollout(logs / "manual", (1, 1, 1), ())
    rollout(logs / "model", (0, 0), (0, 1))
    with running(learner) as remote:
        infer = Infer(cfg, logs, remote)
        infer.complete({"request_id": "r1", "trajectory_dir": "model"})
        revision = infer.revision
        with pytest.raises(ValueError, match="Missing frozen policy"):
            infer.complete({"request_id": "r2", "trajectory_dir": "manual"})
        assert learner.state["revision"] == revision
        assert learner.state["episodes"] == ["model"]


def test_human_upload(checkpoint, tmp_path):  # noqa: F811
    from zipfile import ZipFile

    from safetensors.numpy import load

    cfg = setup_config("awr", tmp_path)
    learner = Train(cfg, tmp_path / "train")
    logs = tmp_path / "logs"
    path = rollout(logs / "mixed", [0, 1, 1, 1, 1, 0], [0, 5])
    (path / "task_instruction.txt").write_text("insert")
    for name in ("action", "proprio"):
        np.save(path / f"{name}.npy", np.arange(42, dtype=np.float32).reshape(6, 7))
    with running(learner) as remote:
        infer = Infer(cfg, logs, remote)
        stream = io.BytesIO()
        infer._pack(stream, "r1", [path])
    with ZipFile(stream) as archive:
        assert json.loads(archive.read("1/meta.json")) == {
            "source": "human",
            "task": "insert",
            "episode_id": "mixed:seg001",
        }
        samples = load(archive.read("1/human.safetensors"))
        assert set(samples) == {"indices", "primary", "wrist", "action", "proprio"}
        assert samples["indices"].tolist() == [0, 2]
        assert samples["primary"][:, 0, 0, 0].tolist() == [1, 3]
        assert samples["wrist"][:, 0, 0, 0].tolist() == [1, 3]
        np.testing.assert_equal(samples["action"], np.load(path / "action.npy")[1:5])
        np.testing.assert_equal(samples["proprio"], np.load(path / "proprio.npy")[[1, 3]])


def test_reject_incomplete_demo_before_inversion(checkpoint, tmp_path):  # noqa: F811
    from zipfile import ZipFile

    from safetensors.numpy import save

    from nsl_robot.inverse.samples import read_demo

    cfg = setup_config("awr", tmp_path)
    learner = Train(cfg, tmp_path / "train")
    path = rollout(tmp_path / "human", [1] * 4, [])
    demo = read_demo(cfg, path, None)
    samples = demo.pop("samples")
    demo["source"] = "human"
    revision = learner.state["revision"]

    def submit(data):
        stream = io.BytesIO()
        with ZipFile(stream, "w") as archive:
            archive.comment = b'{"request_id":"r1"}'
            archive.writestr("0/meta.json", json.dumps(demo))
            if data:
                archive.writestr("0/human.safetensors", save(data))
        stream.seek(0)
        learner.apply(stream, "r1", "unused")

    with pytest.raises(ValueError, match="updated Infer"):
        submit(None)
    with pytest.raises(ValueError, match="proprio"):
        submit(dict(samples, proprio=samples["proprio"][:1]))
    with pytest.raises(ValueError, match="action"):
        submit(dict(samples, action=samples["action"] * np.nan))
    with pytest.raises(ValueError, match="indices"):
        submit(dict(samples, indices=np.array([0, 1])))
    with pytest.raises(ValueError, match="wrist"):
        submit(dict(samples, wrist=samples["wrist"][:1]))
    with pytest.raises(ValueError, match="fields"):
        submit(dict(samples, noise_action=np.ones((2, 32), dtype=np.float32)))
    demo["task"] = " "
    with pytest.raises(ValueError, match="task"):
        submit(samples)
    assert learner.state["revision"] == revision
    assert learner.agent is None

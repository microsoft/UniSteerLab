import io
import json
import threading
from contextlib import contextmanager
from http.client import HTTPConnection

import msgpack
import numpy as np
import pytest
import torch
from PIL import Image

from nsl_robot.services import Infer, Train, server
from test_smolvla import checkpoint, observation, setup_config  # noqa: F401


@contextmanager
def running(service):
    with server(service, 0) as http:
        worker = threading.Thread(target=http.serve_forever, kwargs={"poll_interval": 0.02})
        worker.start()
        try:
            yield http.server_port
        finally:
            http.shutdown()
            worker.join()


def post(port, path, body, expected=200):
    conn = HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        conn.request("POST", path, body=body)
        resp = conn.getresponse()
        payload = resp.read()
        assert resp.status == expected, payload[:400]
        if resp.getheader("Content-Type") == "application/msgpack":
            return msgpack.unpackb(payload)
        return json.loads(payload)
    finally:
        conn.close()


def encode(camera):
    blob = io.BytesIO()
    Image.fromarray(camera[0].permute(1, 2, 0).numpy()).save(blob, format="PNG")
    return blob.getvalue()


def collect(port, folder, success):
    folder.mkdir(parents=True)
    steps = []
    frames = [observation(i) for i in range(4)]
    for i, frame in enumerate(frames):
        request = dict(
            o=encode(frame["image"]),
            w=encode(frame["image_wrist"]),
            s=frame["proprio"].numpy().tobytes(),
            t=frame["task_description"][0],
        )
        response = post(port, "/act_dsrl_full", msgpack.packb(request))
        assert len(np.frombuffer(response["action"], np.float32)) == 4 * 7
        meta = response["meta"]
        steps.append(dict(step_index=i, state=meta["state"], noise_action=meta["noise_action"]))
    for key, name in (("image", "primary"), ("image_wrist", "wrist")):
        np.save(folder / f"{name}.npy", torch.cat([f[key] for f in frames]).numpy())
    (folder / "meta.json").write_text(json.dumps(dict(success=success)))
    payload = dict(request_id=folder.name, steps=steps)
    (folder / "dsrl_episode.msgpack").write_bytes(msgpack.packb(payload))
    return meta


@pytest.mark.parametrize("name", ["ppo", "sac", "awr"])
def test_services(name, checkpoint, tmp_path):  # noqa: F811
    cfg = setup_config(name, tmp_path)
    learner = Train(cfg, tmp_path / "train")
    root = tmp_path / "logs"
    root.mkdir()
    with running(learner) as remote:
        post(remote, "/act_dsrl_full", b"", 400)
        post(remote, "/rollout_complete", b"", 400)
        infer = Infer(cfg, root, remote)
        initial = [w.detach().clone() for w in infer.trainer.actor.parameters()]
        with running(infer) as local:
            post(local, "/actor", b"", 400)
            assert post(local, "/register_rollout", "{}")["request_id"]
            post(local, "/act_dsrl_full", msgpack.packb({"deterministic": True}), 400)
            meta = collect(local, root / "round" / "a", True)
            assert meta["sampling_mode"] == (
                "initial_random_bypass" if name == "sac" else "stochastic"
            )
            assert meta["initial_rollout_bypass_actor"] == (name == "sac")
            assert meta["actor_checkpoint_path"] == learner.state["checkpoint"]
            collect(local, root / "round" / "b", False)

            def submit(folder, rid, expected=200):
                msg = json.dumps(dict(trajectory_dir=folder, request_id=rid, wait=True))
                return post(local, "/rollout_complete", msg, expected)

            submit("..", "outside", 400)
            current = infer.revision
            infer.revision = "stale"
            assert "Stale" in submit("round", "r1", 400)["error"]
            infer.revision = current
            if name == "ppo":
                path = root / "round" / "a" / "primary.npy"
                pixels = np.load(path)
                np.save(path, pixels + 1)
                assert "observation mismatch" in submit("round", "r1", 400)["error"]
                assert learner.trainer.update_step == 0
                np.save(path, pixels)
            reply = submit("round", "r1")
            assert reply["step"] == infer.trainer.update_step > 0
            assert submit("round", "r1") == reply
            assert "already trained" in submit("round", "r2", 400)["error"]
            (root / "round" / "a" / "meta.json").write_text('{"success": false}')
            assert "reused" in submit("round", "r1", 400)["error"]
            restored = Train(cfg, tmp_path / "train")
            assert restored.trainer.update_step == reply["step"]
            assert any(
                not torch.equal(a, b) for a, b in zip(initial, infer.trainer.actor.parameters())
            )
            for a, b in zip(restored.trainer.actor.parameters(), infer.trainer.actor.parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            if name == "ppo":
                assert restored.trainer.policy_id == infer.trainer.policy_id


def test_pi0_sync_rejects_pi05(monkeypatch, tmp_path):
    from test_round import small_config

    monkeypatch.setattr("nsl_robot.services.InferenceAgent", lambda cfg: None)
    learner = Train(small_config("ppo", "pi0"), tmp_path / "train")
    with running(learner) as remote:
        Infer(small_config("ppo", "pi0"), tmp_path, remote)
        with pytest.raises(ValueError, match="policy type"):
            Infer(small_config("ppo", "pi05"), tmp_path, remote)

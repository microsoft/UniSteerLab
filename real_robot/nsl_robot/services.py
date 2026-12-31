"""Single-writer NSL services. Use SSH forwarding between trusted hosts."""

import hashlib
import io
import json
import tempfile
import uuid
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import RLock, Thread
from time import monotonic, sleep
from urllib.parse import parse_qs, urlencode, urlsplit
from zipfile import ZipFile

import msgpack
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load, save

from nsl_robot.agent.inference_agent import InferenceAgent
from nsl_robot.dataset.rollouts import controller_episodes, directories
from nsl_robot.inverse.pipeline import invert_demos, prepare_episodes
from nsl_robot.inverse.samples import read_demo
from nsl_robot.model.policy_config import check_actor_policy_type
from nsl_robot.policy_identity import check_identity, policy_identity
from nsl_robot.round_jobs import BusyError, TrainingJobs
from nsl_robot.rollout_transfer import read_episodes, validate_demo, write_episode
from nsl_robot.rounds import collect_decision, make_trainer, update_round
from nsl_robot.tool.ppo_rollout import decision_key

MAX_UPLOAD = 8 * 1024**3
LOOPBACK = "127.0.0.1"


class Train:
    def __init__(self, cfg, output, resume=None):
        self.cfg = cfg
        self.agent = None
        self.identity = policy_identity(cfg)
        self.root = Path(output)
        self.root.mkdir(parents=True, exist_ok=True)
        self.current = self.root / "current.json"
        if self.current.exists():
            if resume:
                raise ValueError("Use --resume only with an empty run directory")
            self.state = json.loads(self.current.read_text())
            check_identity(self.state.get("identity"), self.identity)
            self.trainer = make_trainer(cfg, self.root / self.state["checkpoint"])
        else:
            self.trainer = make_trainer(cfg, resume)
            self._commit({}, [])
        self.jobs = TrainingJobs(self)

    def _commit(self, rounds, episodes):
        revision = uuid.uuid4().hex
        state = dict(
            revision=revision,
            checkpoint=revision + ".pt",
            rounds=rounds,
            episodes=episodes,
            identity=self.identity,
        )
        with tempfile.TemporaryDirectory(dir=self.root) as temp:
            stage = Path(temp)
            self.trainer.save_checkpoint(stage / "learner.pt")
            (stage / "state.json").write_text(json.dumps(state))
            (stage / "learner.pt").replace(self.root / state["checkpoint"])
            (stage / "state.json").replace(self.current)
        self.state = state

    def actor(self):
        weights = {
            k: v.detach().cpu().contiguous() for k, v in self.trainer.actor.state_dict().items()
        }
        return msgpack.packb(
            dict(
                algorithm=self.cfg.dsrl.trainer,
                policy_type=self.trainer.policy_type,
                revision=self.state["revision"],
                checkpoint=self.state["checkpoint"],
                policy_id=getattr(self.trainer, "policy_id", None),
                step=self.trainer.update_step,
                actor=save(weights),
                identity=self.identity,
            )
        )

    def _invert(self, demos, identity):
        if self.cfg.dsrl.trainer != "nsl_awr":
            raise ValueError("Human guidance requires AWR")
        for demo in demos:
            validate_demo(self.cfg, demo, self.trainer.pixel_shape[:2])
        if not identity or not self.identity:
            raise ValueError("Missing frozen policy or statistics for AWR demonstrations")
        check_identity(identity, self.identity)
        if self.agent is None:
            check_identity(self.identity, policy_identity(self.cfg))
            self.agent = InferenceAgent(self.cfg)
        return invert_demos(self.cfg, self.agent, self.trainer, demos)

    @staticmethod
    def identify(stream):
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        with ZipFile(stream) as archive:
            rid = json.loads(archive.comment)["request_id"]
        if not isinstance(rid, str) or not rid:
            raise ValueError("Expected a round ID")
        return rid, digest

    def apply(self, stream, rid, digest):
        with ZipFile(stream) as archive, tempfile.TemporaryDirectory(dir=self.root) as tmp:
            request = json.loads(archive.comment)
            episodes = list(read_episodes(archive, Path(tmp)))
        ids = [e["episode_id"] for e in episodes]
        if set(ids).intersection(self.state["episodes"]):
            raise ValueError("An episode was already trained")
        episodes = prepare_episodes(
            episodes, lambda demos: self._invert(demos, request.get("identity"))
        )
        try:
            metrics = update_round(self.trainer, rid, episodes)
            self._commit({**self.state["rounds"], rid: digest}, self.state["episodes"] + ids)
        except Exception:
            self.trainer = make_trainer(self.cfg, self.root / self.state["checkpoint"])
            raise
        print(
            json.dumps(dict(round_id=rid, step=self.trainer.update_step, metrics=metrics)),
            flush=True,
        )
        return self.actor()


def _camera(data, shape):
    with Image.open(io.BytesIO(data)) as image:
        if image.size != tuple(reversed(shape)):
            raise ValueError("Unexpected camera resolution")
        return torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1).unsqueeze(0)


class Infer:
    def __init__(self, cfg, root, train_port):
        self.root = Path(root).resolve(strict=True)
        self.agent = InferenceAgent(cfg)
        self.trainer = make_trainer(cfg)
        self.port = train_port
        self.cfg = cfg
        self.receipts = self.root / ".receipts"
        self.receipts.mkdir(exist_ok=True)
        self.identity = policy_identity(cfg)
        self.lock = RLock()
        self.pending = None
        self.results = {}
        self._sync()

    def _request(self, route, body=b"", size=0, *, method="POST"):
        conn = HTTPConnection(LOOPBACK, self.port, timeout=1800)
        try:
            conn.request(
                method,
                route,
                body,
                {"Content-Length": str(size), "X-Revision": getattr(self, "revision", "")},
            )
            response = conn.getresponse()
            data = response.read()
            if response.status == 409:
                raise BusyError(json.loads(data)["error"])
            if response.status not in (200, 202):
                raise ValueError(json.loads(data)["error"])
            return msgpack.unpackb(data) if route == "/actor" else json.loads(data)
        finally:
            conn.close()

    def _sync(self):
        result = self._request("/actor")
        if result["algorithm"] != self.cfg.dsrl.trainer:
            raise ValueError("Infer and Train use different algorithms")
        check_actor_policy_type(self.trainer.policy_type, result)
        check_identity(result.get("identity"), self.identity)
        with self.lock:
            self.trainer.actor.load_state_dict(load(result["actor"]), strict=True)
            self.trainer.update_step = result["step"]
            if result["policy_id"]:
                self.trainer.policy_id = result["policy_id"]
            self.revision = result["revision"]
            self.checkpoint = result["checkpoint"]

    def _inputs(self, data, legacy):
        shape = self.trainer.pixel_shape[:2]
        state = np.frombuffer(data["s"], dtype=np.float32).copy().reshape(1, 7)
        if not np.isfinite(state).all() or not isinstance(data["t"], str):
            raise ValueError("Expected a finite pose and a task string")
        return dict(
            image=_camera(data["o"], shape),
            image_wrist=_camera(data["w"], shape) if "w" in data or not legacy else None,
            proprio=torch.from_numpy(state),
            task_description=[data["t"]],
        )

    @torch.no_grad()
    def act(self, data, *, legacy=False, baseline=False):
        deterministic = bool(data.get("deterministic"))
        if deterministic and not legacy:
            raise ValueError("Training requires stochastic actions")
        inputs = self._inputs(data, legacy)
        if baseline:
            batch = self.agent.build_decode_inputs(**inputs)
            adapter = self.agent.adapter
            raw = adapter.predict_action_chunk(self.agent.policy, batch)
            action = adapter.postprocess_action(raw)[0].float().cpu().numpy()
            if not np.isfinite(action).all():
                raise ValueError("Non-finite action")
            return msgpack.packb(action.tobytes())
        with self.lock:
            return self._act_with_noise(inputs, deterministic)

    def _act_with_noise(self, inputs, deterministic):
        obs = self.agent.build_dsrl_observation(**inputs)
        record = collect_decision(self.trainer, obs, deterministic=deterministic)
        noise = record["noise_action"]
        action, info = self.agent.inference_from_noise(noise_action=noise, **inputs)
        if not np.isfinite(action).all():
            raise ValueError("Non-finite action")
        if "ppo" in record:
            key = decision_key(obs["state"], noise)
            (self.receipts / key).write_text(json.dumps(record["ppo"]))
        prior = self.cfg.dsrl.trainer == "nsl_sac" and self.trainer.update_step == 0
        meta = dict(
            state=obs["state"].reshape(-1).tolist(),
            noise_action=noise.tolist(),
            action_pred_norm=info["action_pred_norm"].tolist(),
            inference_chunk_size=len(action),
            actor_update_step=self.trainer.update_step,
            actor_checkpoint_path=self.checkpoint,
            deterministic=deterministic and not prior,
            sampling_mode="initial_random_bypass"
            if prior
            else ("deterministic" if deterministic else "stochastic"),
            sampling_temperature=1.0,
            initial_rollout_bypass_actor=prior,
        )
        return msgpack.packb(dict(action=action.tobytes(), meta=meta))

    def _record(self, index, step):
        state = np.asarray(step["observation"]["state"]).reshape(-1).tolist()
        noise = np.asarray(step["noise_action"]).reshape(-1).tolist()
        record = dict(step_index=index, state=state, noise_action=noise)
        if self.cfg.dsrl.trainer == "nsl_ppo":
            path = self.receipts / decision_key(state, noise)
            if not path.is_file():
                raise ValueError("PPO requires receipts from this Infer service")
            record["ppo"] = json.loads(path.read_text())
        return record

    def _read_demo(self, path, span):
        return read_demo(self.cfg, path, span)

    def _pack(self, stream, rid, paths):
        loader = self._read_demo if self.cfg.dsrl.trainer == "nsl_awr" else None
        count = 0
        with ZipFile(stream, "w") as archive:
            archive.comment = json.dumps(dict(request_id=rid, identity=self.identity)).encode()
            for path in paths:
                if any(item.is_symlink() for item in path.rglob("*")):
                    raise ValueError("Trajectory files must not be symbolic links")
                for episode in controller_episodes(
                    path, loader, require_id=True, image_size=self.trainer.pixel_shape[:2]
                ):
                    write_episode(archive, count, episode, self._record)
                    count += 1
        if not count:
            raise ValueError("No model decisions or successful AWR demonstrations")

    def _paths(self, request):
        if not request.get("trajectory_dir"):
            raise ValueError("Expected trajectory_dir")
        directory = (self.root / Path(request["trajectory_dir"]).expanduser()).resolve(strict=True)
        if not directory.is_relative_to(self.root):
            raise ValueError("Trajectory directory outside collection root")
        paths = list(directories(directory))
        rid = request["request_id"]
        if not isinstance(rid, str) or not rid or not paths:
            raise ValueError("Expected request_id and controller trajectories")
        if int(request.get("num_trajectories", 0)) not in (0, len(paths)):
            raise ValueError("Incomplete round")
        return rid, paths

    def complete(self, request):
        rid, paths = self._paths(request)
        wait = request.get("wait", True)
        if type(wait) is not bool:
            raise ValueError("wait must be a boolean")
        with self.lock:
            if self.pending and self.pending != rid:
                raise BusyError("Infer is busy with another round")
        with tempfile.TemporaryFile() as stream:
            self._pack(stream, rid, paths)
            size = stream.tell()
            if size > MAX_UPLOAD:
                raise ValueError("Round exceeds upload limit")
            stream.seek(0)
            self._request("/rollout_complete", stream, size)
        with self.lock:
            if not self.pending:
                self.pending = rid
                self.results.pop(rid, None)
                Thread(target=self._publish, args=(rid,)).start()
        if not wait:
            return dict(status="accepted", request_id=rid)
        result = self._wait(rid)
        return dict(status="ok", request_id=rid, step=result["step"])

    def _remote_status(self, rid):
        return self._request("/rollout_status?" + urlencode({"request_id": rid}), method="GET")

    def _completed(self, rid):
        return dict(
            status="completed",
            request_id=rid,
            step=self.trainer.update_step,
            publication=dict(status="ok", policy_version=self.revision),
        )

    def status(self, rid):
        with self.lock:
            if rid == self.pending:
                return dict(status="training", request_id=rid)
            if rid in self.results:
                return self.results[rid]
        result = self._remote_status(rid)
        if result["status"] == "completed":
            # Infer may have restarted while Train was still updating this round.
            if result["revision"] != self.revision:
                self._sync()
            return self._completed(rid)
        return result

    def _wait(self, rid, *, remote=False):
        deadline = monotonic() + 1800
        delay = 0.05
        while monotonic() < deadline:
            result = self._remote_status(rid) if remote else self.status(rid)
            if result["status"] == "completed":
                return result
            if result["status"] != "training":
                raise ValueError(result.get("error", "Unknown round"))
            sleep(delay)
            delay = min(1.0, delay * 2)
        raise TimeoutError("Timed out waiting for the training round")

    def _publish(self, rid):
        try:
            self._wait(rid, remote=True)
            self._sync()
            result = self._completed(rid)
        except Exception as error:
            result = dict(status="failed", request_id=rid, error=str(error))
        with self.lock:
            self.results[rid] = result
            self.pending = None


class Handler(BaseHTTPRequestHandler):
    def dispatch(self, service):
        size = int(self.headers.get("Content-Length", 0))
        if isinstance(service, Train):
            if self.path == "/rollout_complete":
                return self.upload(service, size)
            if self.path == "/actor" and not size:
                return service.jobs.published
            raise ValueError("Expected an actor request or a completed rollout")
        if not 0 <= size <= 8 * 1024**2:
            raise ValueError("Invalid request size")
        return self.controller_request(service, self.rfile.read(size))

    def controller_request(self, service, body):
        if self.path in ("/act", "/act_unisteer"):
            return service.act(msgpack.unpackb(body), legacy=True, baseline=self.path == "/act")
        if self.path == "/submit_rollout":
            request = json.loads(body)
            request["request_id"] = request.get("request_id") or "rollout_" + uuid.uuid4().hex
            return service.complete(request)
        if self.path == "/act_dsrl_full":
            return service.act(msgpack.unpackb(body))
        if self.path == "/rollout_complete":
            request = json.loads(body)
            request.setdefault("wait", service.cfg.dsrl.trainer != "nsl_awr")
            return service.complete(request)
        if self.path == "/register_rollout":
            data = json.loads(body)
            return dict(status="ok", request_id=data.get("request_id") or uuid.uuid4().hex)
        raise ValueError("Unknown endpoint")

    def upload(self, service, size):
        if not 0 < size <= MAX_UPLOAD:
            raise ValueError("Invalid upload size")
        # The worker takes a duplicate descriptor. Use a single unbuffered file offset.
        with tempfile.TemporaryFile(dir=service.root, buffering=0) as stream:
            while size:
                block = self.rfile.read(min(size, 1024**2))
                if not block:
                    raise ValueError("Truncated upload")
                stream.write(block)
                size -= len(block)
            stream.seek(0)
            rid = service.jobs.start(stream, self.headers.get("X-Revision"))
            return dict(status="accepted", request_id=rid)

    def query(self, service):
        url = urlsplit(self.path)
        if url.path == "/rollout_status":
            rid = parse_qs(url.query).get("request_id", [""])[0]
            if not rid:
                raise ValueError("Expected request_id")
            return service.jobs.status(rid) if isinstance(service, Train) else service.status(rid)
        if isinstance(service, Train) and url.path == "/status":
            return service.jobs.summary()
        if isinstance(service, Infer) and url.path in ("/actor_status", "/dsrl_actor_status"):
            with service.lock:
                actor = dict(
                    ready=True,
                    update_step=service.trainer.update_step,
                    checkpoint_path=service.checkpoint,
                    policy_version=service.revision,
                )
            return dict(status="ok", actor=actor)
        raise LookupError("Unknown endpoint")

    def do_GET(self):
        self._handle(self.query)

    def do_POST(self):
        self._handle(self.dispatch)

    def _handle(self, operation):
        try:
            result = operation(self.server.service)
            status = 202 if isinstance(result, dict) and result.get("status") == "accepted" else 200
        except BusyError as exc:
            status, result = 409, dict(error=str(exc))
        except Exception as exc:
            self.log_error("%s: %s", type(exc).__name__, exc)
            result = dict(error=str(exc))
            status = 404 if self.command == "GET" and isinstance(exc, LookupError) else 400
        self.respond(status, result)

    def respond(self, status, result):
        binary = isinstance(result, bytes)
        body = result if binary else json.dumps(result).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/msgpack" if binary else "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def server(service, port):
    http = HTTPServer((LOOPBACK, port), Handler)
    http.service = service
    return http

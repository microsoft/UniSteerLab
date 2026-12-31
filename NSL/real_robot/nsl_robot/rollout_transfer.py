"""Round archives contain model decisions or physical human demonstrations."""

import json
import shutil
from zipfile import ZIP_STORED

import msgpack
import numpy as np
from safetensors import numpy as tensors

from nsl_robot.inverse.samples import decision_windows
from nsl_robot.rounds import load_episode

MODEL_FILES = ("primary.npy", "wrist.npy", "dsrl_episode.msgpack")
HUMAN_FILE = "human.safetensors"


def write_episode(archive, index, episode, record):
    def write(name, data):
        with archive.open(f"{index}/{name}", "w") as output:
            output.write(data)

    if "samples" in episode:
        meta = {"source": "human", "task": episode["task"], "episode_id": episode["episode_id"]}
        write("meta.json", json.dumps(meta).encode())
        write(HUMAN_FILE, tensors.save(episode["samples"]))
        return

    # Reindex only the decision frames sent to Train. Raw controller files stay in place.
    steps = episode["steps"]
    records = [record(i, step) for i, step in enumerate(steps)]
    payload = {"request_id": episode["episode_id"], "steps": records}
    write("meta.json", json.dumps({"success": episode["success"]}).encode())
    write("dsrl_episode.msgpack", msgpack.packb(payload))
    for name, channel in (("primary", 0), ("wrist", 3)):
        frames = []
        for step in steps:
            pixels = step["observation"]["pixels"]
            frames.append(pixels.reshape(*pixels.shape[:2], 6)[:, :, channel : channel + 3])
        with archive.open(f"{index}/{name}.npy", "w") as output:
            np.save(output, np.stack(frames), allow_pickle=False)


def _members(archive):
    names = archive.namelist()
    if not names or len(set(names)) != len(names):
        raise ValueError("Expected distinct files in a nonempty round")
    for info in archive.infolist():
        if info.compress_type != ZIP_STORED or info.file_size != info.compress_size:
            raise ValueError("Only uncompressed trajectory files are accepted")
    return set(names)


def _read_model(archive, remaining, prefix, folder, metadata):
    folder.mkdir()
    (folder / "meta.json").write_bytes(metadata)
    for name in MODEL_FILES:
        remaining.remove(prefix + name)
        with archive.open(prefix + name) as src, (folder / name).open("xb") as dst:
            shutil.copyfileobj(src, dst)
    return load_episode(folder)


def _read_human(archive, remaining, prefix, meta):
    name = prefix + HUMAN_FILE
    if name not in remaining:
        raise ValueError("Resubmit raw human demonstrations with an updated Infer service")
    remaining.remove(name)
    return {
        "episode_id": meta["episode_id"],
        "task": meta["task"],
        "samples": tensors.load(archive.read(name)),
    }


def read_episodes(archive, root):
    remaining = _members(archive)
    index = 0
    while remaining:
        prefix = f"{index}/"
        meta_name = prefix + "meta.json"
        remaining.remove(meta_name)
        metadata = archive.read(meta_name)
        meta = json.loads(metadata)
        if meta.get("human_prefix"):
            raise ValueError("Resubmit with an Infer service that splits human takeovers")
        source = meta.get("source", "model")
        if source == "human":
            yield _read_human(archive, remaining, prefix, meta)
        elif source == "model":
            yield _read_model(archive, remaining, prefix, root / str(index), metadata)
        else:
            raise ValueError("Unknown trajectory source")
        index += 1


def _physical(samples, name, shape):
    values = samples[name]
    if values.shape != shape or values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError(f"Expected finite {name} samples with shape {shape}")


def validate_demo(cfg, demo, image_size):
    if not isinstance(demo["task"], str) or not demo["task"].strip():
        raise ValueError("Expected a task instruction")
    samples = demo["samples"]
    cameras = ("primary", "wrist") if cfg.data.finetune.get("wrist_key") else ("primary",)
    if set(samples) != {"action", "proprio", "indices", *cameras}:
        raise ValueError("Unexpected human demonstration fields")
    length = len(samples["action"])
    _physical(samples, "action", (length, cfg.action_dim))
    expected = decision_windows(cfg, length)[:, 0]
    if not np.array_equal(expected, samples["indices"]):
        raise ValueError("Human decision indices do not match the training configuration")
    _physical(samples, "proprio", (len(expected), cfg.proprio_dim))
    _validate_cameras(samples, cameras, (len(expected), 3, *image_size))


def _validate_cameras(samples, cameras, shape):
    for key in cameras:
        frames = samples[key]
        if frames.shape != shape or frames.dtype != np.uint8:
            raise ValueError(f"Expected one RGB {key} frame per human decision")

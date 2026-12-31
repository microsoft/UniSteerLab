"""Exercise the robot API with small native LeRobot policies."""

import json
from pickle import UnpicklingError
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.smolvla import processor_smolvla, smolvlm_with_expert
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.processor import TokenizerProcessorStep
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, SmolVLMConfig

from nsl_robot.agent.inference_agent import InferenceAgent
from nsl_robot.config import load_learner_config
from nsl_robot.rounds import human_episode, make_trainer, predict_chunk, update_round
from train import parse_args


@pytest.mark.parametrize("name", ["ppo", "sac", "awr"])
def test_model_selection(name, tmp_path):
    args = [name, "--device", "cpu", "--init", "--output", str(tmp_path / "initial.pt")]
    _, old = parse_args(args)
    assert old.openpi_policy_type == "pi05" and old.dsrl.state_dim == 2055
    _, cfg = parse_args([*args, "--model", "smolvla"])
    assert cfg.policy_type == "smolvla" and "openpi_policy_type" not in cfg
    assert cfg.dsrl.state_dim == 967 and cfg.dsrl.noise_action_dim == 32
    assert cfg.dsrl.noise_parameterization == "repeat"
    assert cfg.data.finetune.overwrite_stats is None
    assert cfg.data.finetune.action_normalization_mode == "MEAN_STD"
    assert cfg.data.finetune.state_normalization_mode == "MEAN_STD"
    assert cfg.inference_chunk_size == cfg.horizon_steps == 50
    assert cfg.dsrl.trainer == "nsl_" + name


def test_incompatible_actor_or_model_is_rejected(tmp_path):
    cfg = load_learner_config("sac", model="smolvla", device="cpu")
    cfg.dsrl.state_dim = 2055
    with pytest.raises(ValueError, match="state_dim"):
        make_trainer(cfg)
    path = tmp_path / "model.yaml"
    path.write_text("openpi_policy_type: pi05\n")
    with pytest.raises(ValueError, match="conflict"):
        load_learner_config("ppo", model="smolvla", config=path)


def small_backbone():
    return SmolVLMConfig(
        text_config=dict(
            model_type="llama",
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            vocab_size=64,
            pad_token_id=0,
        ),
        vision_config=dict(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            image_size=16,
            patch_size=4,
        ),
        scale_factor=2,
        image_token_id=63,
        pad_token_id=0,
    )


def small_tokenizer():
    backend = Tokenizer(
        WordLevel({"[PAD]": 0, "[UNK]": 1, "synthetic": 2, "manipulation": 3}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]")


def install_small_assets(monkeypatch):
    monkeypatch.setattr(
        smolvlm_with_expert.AutoConfig, "from_pretrained", lambda *a, **k: small_backbone()
    )
    monkeypatch.setattr(
        smolvlm_with_expert.AutoProcessor,
        "from_pretrained",
        lambda *a, **k: SimpleNamespace(
            tokenizer=SimpleNamespace(fake_image_token_id=61, global_image_token_id=62)
        ),
    )
    tokenizer = small_tokenizer()
    monkeypatch.setattr(
        processor_smolvla,
        "TokenizerProcessorStep",
        lambda **kwargs: TokenizerProcessorStep(tokenizer=tokenizer, **kwargs),
    )


@pytest.fixture
def checkpoint(monkeypatch, tmp_path):
    """Use the native transformer and flow, substituting only local model/tokenizer assets."""
    install_small_assets(monkeypatch)
    torch.manual_seed(8)
    image = PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64))
    config = SmolVLAConfig(
        device="cpu",
        chunk_size=4,
        n_action_steps=4,
        num_steps=3,
        vlm_model_name="test-small",
        num_vlm_layers=2,
        expert_width_multiplier=0.75,
        resize_imgs_with_padding=(16, 16),
        pad_language_to="max_length",
        tokenizer_max_length=8,
        input_features={
            "observation.images.image": image,
            "observation.images.image2": image,
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(7,)),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))},
    )
    policy = SmolVLAPolicy(config).eval()
    policy.save_pretrained(tmp_path / "pretrained")
    stats = {k: {"mean": [0.5] * 7, "std": [1.5] * 7} for k in ("proprio", "action")}
    (tmp_path / "dataset_statistics_train.json").write_text(json.dumps(stats))
    return policy


def setup_config(name, root):
    from test_round import small_config

    cfg = small_config(name, "smolvla")
    cfg.inference_checkpoint_path = str(root / "pretrained")
    cfg.data.finetune.stats_data_path = str(root)
    cfg.horizon_steps = cfg.inference_chunk_size = 4
    cfg.control_replan_interval = 2
    cfg.image_resolution = [64, 64]
    cfg.num_inference_steps = 3
    cfg.mixture.vlm.hidden_size = 32
    cfg.dsrl.state_dim = 39
    if name == "awr":
        cfg.dsrl_inverse_sft.fixed_point_iters = 3
    return cfg


def observation(i):
    return dict(
        image=torch.full((1, 3, 64, 64), i * 35, dtype=torch.uint8),
        image_wrist=torch.full((1, 3, 64, 64), 255 - i * 35, dtype=torch.uint8),
        proprio=torch.arange(7).float()[None, :] * 0.1 + i * 0.1,
        task_description=["synthetic manipulation"],
    )


@pytest.mark.parametrize("name", ["ppo", "sac", "awr"])
def test_frozen_policy_round(name, checkpoint, tmp_path):
    cfg = setup_config(name, tmp_path)
    agent = InferenceAgent(cfg)
    trainer = make_trainer(cfg)
    assert all(not p.requires_grad for p in agent.policy.parameters())
    initial = [p.detach().clone() for p in trainer.actor.parameters()]
    episodes = []
    for i in range(2):
        steps = []
        for t in range(4):
            raw = observation(t)
            actions, record = predict_chunk(agent, trainer, **raw)
            steps.append(record)
            obs = record["observation"]
            assert obs["state"].shape == (39, 1)
            np.testing.assert_allclose(obs["state"][:7, 0], raw["proprio"][0].numpy())
            assert record["noise_action"].shape == (32,)
            batch = agent.build_decode_inputs(**raw)
            noise = torch.from_numpy(record["noise_action"]).reshape(1, 1, 32).repeat(1, 4, 1)
            expected = checkpoint.predict_action_chunk(batch, noise=noise)
            assert actions.shape == (4, 7)
            torch.testing.assert_close(torch.from_numpy(actions), expected[0] * 1.5 + 0.5)
        episodes.append(dict(episode_id=str(i), success=bool(i), steps=steps))
    update_round(trainer, "first", episodes)
    assert trainer.update_step > 0
    assert any(not torch.equal(a, b) for a, b in zip(initial, trainer.actor.parameters()))
    trainer.save_checkpoint(tmp_path / "learner.pt")
    restored = make_trainer(cfg, tmp_path / "learner.pt")
    assert restored.update_step == trainer.update_step
    for before, after in zip(checkpoint.parameters(), agent.policy.parameters()):
        torch.testing.assert_close(before, after, rtol=0, atol=0)


def write_demo(tmp_path):
    demo = tmp_path / "human"
    demo.mkdir()
    (demo / "meta.json").write_text(
        json.dumps(dict(success=True, human_collect=True, task="synthetic manipulation"))
    )
    for key, field in (("primary", "image"), ("wrist", "image_wrist"), ("proprio", "proprio")):
        np.save(demo / f"{key}.npy", torch.cat([observation(t)[field] for t in range(4)]).numpy())
    np.save(demo / "action.npy", np.zeros((4, 7), dtype=np.float32))
    return demo


def test_smolvla_human_awr(checkpoint, tmp_path):
    cfg = setup_config("awr", tmp_path)
    agent = InferenceAgent(cfg)
    trainer = make_trainer(cfg)
    demo = write_demo(tmp_path)
    demo_episode = human_episode(cfg, agent, trainer, demo)
    assert demo_episode["source"] == "human"
    assert len(demo_episode["steps"]) == 2
    for step in demo_episode["steps"]:
        assert step["noise_action"].shape == (32,)
        assert np.isfinite(step["noise_action"]).all()
    failure = dict(
        episode_id="failure",
        success=False,
        steps=[predict_chunk(agent, trainer, **observation(t))[1] for t in range(4)],
    )
    update_round(trainer, "demo-round", [failure, demo_episode])
    assert trainer.update_step > 0


def test_padded_prefix_and_checkpoint_formats(checkpoint, tmp_path):
    import draccus

    cfg = setup_config("ppo", tmp_path)
    meta = tmp_path / "pretrained" / "config.json"
    meta.write_text(
        json.dumps(
            dict(
                json.loads(meta.read_text()),
                pretrained_revision=None,
                freeze_text_model=False,
                train_expert_only=None,
            )
        )
    )
    agent = InferenceAgent(cfg)
    raw = observation(1)
    batch = agent.build_decode_inputs(**raw)
    torch.testing.assert_close(batch["observation.state"], (raw["proprio"] - 0.5) / 1.5)
    valid, outputs, _ = agent.adapter._encode_prefix(checkpoint, model_batch=batch, use_cache=True)
    assert not valid.all() and valid[0, -1]
    actual = agent.build_dsrl_observation(**raw)["state"]
    torch.testing.assert_close(torch.from_numpy(actual[7:, 0]), outputs[0][0, -1].float())
    native_pt = tmp_path / "native.pt"
    torch.save(
        dict(policy_config=draccus.encode(checkpoint.config), model=checkpoint.state_dict()),
        native_pt,
    )
    agent.load_checkpoint(str(native_pt))
    np.testing.assert_allclose(agent.build_dsrl_observation(**raw)["state"], actual)
    with pytest.raises(ValueError, match="sibling"):
        agent.load_checkpoint(str(tmp_path.parent / "other.pt"))
    link = tmp_path / "link.pt"
    link.symlink_to(native_pt)
    with pytest.raises(ValueError, match="symlinks"):
        agent.load_checkpoint(str(link))
    torch.save({"unexpected": native_pt}, native_pt)
    with pytest.raises(UnpicklingError):
        agent.load_checkpoint(str(native_pt))
    with pytest.raises(ValueError, match="horizon_steps"):
        agent.adapter.configure_inference(agent.policy, chunk_size=2)


def test_pi05_still_uses_its_own_processor(monkeypatch):
    from lerobot.processor.pipeline import IdentityProcessorStep

    from nsl_robot.model.OpenPi import pi05_original
    from nsl_robot.model.policy_adapter import build_policy_adapter

    monkeypatch.setattr(
        pi05_original, "TokenizerProcessorStep", lambda **_: IdentityProcessorStep()
    )
    cfg = load_learner_config("awr", device="cpu")
    stats = {k: {"q01": [-1.0] * 7, "q99": [1.0] * 7} for k in ("proprio", "action")}
    adapter = build_policy_adapter(cfg, dataset_statistics=stats, device="cpu")
    assert adapter.family == "pi05"
    assert adapter.dsrl_internal_noise_dim() == 32
    assert adapter.policy_config.chunk_size == 50
    assert adapter.observation_to_model_batch(**observation(1))["observation.state"].shape == (1, 7)


def track_full_sft(monkeypatch):
    from nsl_robot.trainer.SFTTrainer import SFTTrainer

    updated = set()
    original_step = SFTTrainer._complete_optimizer_step

    def checked_step(trainer):
        named = dict(trainer.base_model.named_parameters())
        groups = trainer.action_optimizer.param_groups
        assert {id(p) for g in groups for p in g["params"]} == {id(p) for p in named.values()}
        assert all(p.requires_grad for p in named.values())
        before = {
            name: p.detach().clone()
            for name, p in named.items()
            if p.grad is not None and torch.isfinite(p.grad).all() and p.grad.any()
        }
        original_step(trainer)
        for name, value in before.items():
            if not torch.equal(named[name], value):
                updated.update(name.split("."))

    monkeypatch.setattr(SFTTrainer, "_complete_optimizer_step", checked_step)
    return updated


def test_sft_export_reloads_as_frozen_policy(checkpoint, tmp_path, monkeypatch):
    updated = track_full_sft(monkeypatch)
    from sft import finetune

    cfg = setup_config("awr", tmp_path)
    cfg.num_workers = 0
    cfg.pin_memory = False
    demo = write_demo(tmp_path)
    target = tmp_path / "sft"
    loss = finetune(cfg, [demo], target, steps=2, batch_size=2, lr=1e-3)
    assert {
        "vision_model",
        "text_model",
        "connector",
        "lm_expert",
        "action_out_proj",
        "state_proj",
    } <= updated
    assert np.isfinite(loss)
    cfg.inference_checkpoint_path = str(target)
    agent = InferenceAgent(cfg)
    assert all(not p.requires_grad for p in agent.policy.parameters())
    assert any(
        not torch.equal(a, b) for a, b in zip(checkpoint.parameters(), agent.policy.parameters())
    )
    actions, _ = predict_chunk(agent, make_trainer(cfg), **observation(1))
    assert np.isfinite(actions).all() and actions.shape == (4, 7)
    with pytest.raises(FileExistsError):
        finetune(cfg, [demo], target, steps=1, batch_size=2, lr=1e-3)


@pytest.mark.parametrize("model", ["pi0", "pi05"])
def test_openpi_sft_and_inference(model, monkeypatch, tmp_path):
    updated = track_full_sft(monkeypatch)
    if model == "pi0":
        from lerobot.policies.pi0 import modeling_pi0 as pi
        from nsl_robot.model.OpenPi.pi0_original import build_pi0_config as build_config
        policy_class = pi.PI0Policy
    else:
        from lerobot.policies.pi05 import modeling_pi05 as pi
        from nsl_robot.model.OpenPi.pi05_original import build_pi05_config as build_config
        policy_class = pi.PI05Policy
    from sft import finetune
    from test_round import small_config

    base = pi.PaliGemmaForConditionalGenerationWithPiGemma

    def small_paligemma(config):
        vision = config.vision_config
        vision.hidden_size = 32
        vision.num_attention_heads = 4
        vision.intermediate_size = 64
        vision.num_hidden_layers = 1
        vision.patch_size = 8
        vision.projection_dim = config.projection_dim = 32
        return base(config=config)

    monkeypatch.setattr(pi, "get_gemma_config", lambda variant: pi.GemmaConfig(32, 2, 64, 8, 1, 8))
    monkeypatch.setattr(pi, "PaliGemmaForConditionalGenerationWithPiGemma", small_paligemma)
    cfg = small_config("awr", model)
    cfg.num_workers = 0
    cfg.pin_memory = False
    cfg.openpi_tokenizer_path = str(tmp_path / "tokenizer")
    small_tokenizer().save_pretrained(cfg.openpi_tokenizer_path)
    cfg.data.finetune.stats_data_path = str(tmp_path / "stats")
    cfg.dsrl.state_dim = 39
    cfg.image_resolution = [64, 64]
    cfg.horizon_steps = cfg.inference_chunk_size = 4
    cfg.num_inference_steps = cfg.control_replan_interval = 2
    cfg.mixture = dict(vlm=dict(hidden_size=32))
    cfg.inference_checkpoint_path = str(tmp_path / "base")
    policy_class(build_config(cfg, device="cpu")).save_pretrained(
        cfg.inference_checkpoint_path
    )
    dest = tmp_path / "finetuned"
    # The freshly initialized expert has zero residual gates on the first step.
    loss = finetune(cfg, [write_demo(tmp_path)], dest, steps=3, batch_size=2, lr=1e-5)
    assert {
        "vision_tower",
        "language_model",
        "multi_modal_projector",
        "gemma_expert",
        "action_out_proj",
    } <= updated
    if model == "pi0":
        assert "state_proj" in updated
    cfg.inference_checkpoint_path = cfg.data.finetune.stats_data_path = str(dest)
    agent = InferenceAgent(cfg)
    assert all(not p.requires_grad for p in agent.policy.parameters())
    actions, record = predict_chunk(agent, make_trainer(cfg), **observation(1))
    assert np.isfinite(loss) and np.isfinite(actions).all()
    assert actions.shape == (4, 7)
    assert record["observation"]["state"].shape == (39, 1)
    np.testing.assert_allclose(record["observation"]["state"][:7, 0], observation(1)["proprio"][0])
    if model == "pi0":
        trainer = make_trainer(cfg)
        human = human_episode(cfg, agent, trainer, tmp_path / "human")
        assert all(np.isfinite(step["noise_action"]).all() for step in human["steps"])
        with pytest.raises(ValueError, match="horizon_steps"):
            agent.adapter.configure_inference(agent.policy, chunk_size=2)


def small_sft_config(tmp_path):
    from sft import training_config

    cfg = training_config(setup_config("awr", tmp_path))
    cfg.log_dir = str(tmp_path / "run")
    cfg.num_workers = 0
    cfg.pin_memory = False
    cfg.data.finetune.data_path = [str(write_demo(tmp_path))]
    cfg.data.finetune.decision_stride = 1
    cfg.per_device_batch_size = 1
    cfg.global_batch_size = 2
    return cfg


def test_sft_accumulation_eval_resume(checkpoint, tmp_path):
    from nsl_robot.trainer.SFTTrainer import SFTTrainer

    cfg = small_sft_config(tmp_path)
    cfg.max_updates_total = 1
    cfg.eval_interval = cfg.eval_batches = 1
    cfg.data.finetune_val = cfg.data.finetune.copy()
    cfg.save_optimizer_on_final = True
    trainer = SFTTrainer(cfg)
    try:
        trainer.train_offline()
        assert trainer.cnt_batch == 2 and trainer.cnt_update == 1
        assert len(trainer.val_dataset) == 4
        assert trainer.base_model.training
        state = trainer.action_lr_scheduler.state_dict()
        expected = trainer.base_model.model.action_out_proj.weight.detach().clone()
    finally:
        trainer.close()

    cfg.max_updates_total = 2
    resumed = SFTTrainer(cfg)
    try:
        resumed._ensure_initialized()
        assert resumed.cnt_batch == 2 and resumed.cnt_update == 1
        assert resumed.action_lr_scheduler.state_dict() == state
        assert resumed.action_optimizer.state
        assert torch.equal(resumed.base_model.model.action_out_proj.weight, expected)
        resumed.train_offline()
        assert resumed.cnt_batch == 4 and resumed.cnt_update == 2
        assert not torch.equal(resumed.base_model.model.action_out_proj.weight, expected)
    finally:
        resumed.close()


def test_sft_rollout(checkpoint, tmp_path):
    from nsl_robot.trainer.SFTTrainer import SFTTrainer

    cfg = small_sft_config(tmp_path)
    offline = tmp_path / "offline"
    offline.mkdir()
    write_demo(offline)
    cfg.dagger_offline_mix_root = str(offline)
    cfg.dagger_offline_mix_ratio = 1
    cfg.mode = "online"
    cfg.updates_per_rollout = cfg.dagger_min_buffer_size = 1
    trainer = SFTTrainer(cfg)
    try:
        path = trainer.train_on_rollout(cfg.data.finetune.data_path[0])
        assert len(trainer.online_replay_traj_dirs) == 2
        assert trainer.cnt_update == 1
        assert torch.load(path, map_location="cpu", weights_only=False)["cnt_update"] == 1
    finally:
        trainer.close()


@pytest.mark.parametrize("freeze_vision", [True, False])
def test_sft_epoch_partial_batch_and_expert_mode(checkpoint, tmp_path, freeze_vision):
    from nsl_robot.trainer.SFTTrainer import SFTTrainer

    cfg = small_sft_config(tmp_path)
    cfg.train_vlm = False
    cfg.freeze_vision_encoder = freeze_vision
    cfg.max_epochs = 1
    cfg.global_batch_size = 3
    cfg.save_model_freq = 1
    trainer = SFTTrainer(cfg)
    try:
        trainer.train_offline()
        model = trainer.base_model.model
        assert not any(p.requires_grad for p in model.vlm_with_expert.vlm.parameters())
        assert model.action_out_proj.weight.requires_grad
        assert trainer.cnt_epoch == 1 and trainer.cnt_update == 2 and trainer.cnt_batch == 4
    finally:
        trainer.close()


def test_sft_cli_yaml(checkpoint, tmp_path, monkeypatch):
    import sys
    from omegaconf import OmegaConf
    from sft import main

    cfg = small_sft_config(tmp_path)
    cfg.init_ckpt = cfg.pop("inference_checkpoint_path")
    cfg.max_updates_total = 1
    cfg.pop("train_vlm")
    cfg.pop("freeze_vision_encoder")
    recipe = tmp_path / "run.yaml"
    result = tmp_path / "result.json"
    OmegaConf.save(cfg, recipe)
    monkeypatch.setattr(
        sys, "argv", ["sft.py", "--config", str(recipe), "--result_json", str(result)]
    )
    main()
    payload = json.loads(result.read_text())
    assert payload["status"] == "ok"
    state = torch.load(payload["checkpoint_path"], map_location="cpu", weights_only=False)
    assert state["cnt_batch"] == 2 and state["cnt_update"] == 1
    assert state["policy_config"]["train_expert_only"] is False
    assert state["policy_config"]["freeze_vision_encoder"] is False

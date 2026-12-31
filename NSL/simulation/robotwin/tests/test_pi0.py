from types import SimpleNamespace

import torch
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.policies.pi0 import modeling_pi0 as pi
from lerobot.policies.pi0.processor_pi0 import make_pi0_pre_post_processors
from omegaconf import OmegaConf
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from src.envs import build_dsrl_generator
from src.envs.robotwin.smolvla_io import ENV_CAMERA_KEYS, OFFICIAL_IMAGE_FEATURES


def test_pi0_matches_native_policy(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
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
    inputs = {k: PolicyFeature(FeatureType.VISUAL, (3, 32, 32)) for k in OFFICIAL_IMAGE_FEATURES}
    inputs["observation.state"] = PolicyFeature(FeatureType.STATE, (14,))
    config = pi.PI0Config(
        device="cpu",
        image_resolution=(32, 32),
        input_features=inputs,
        output_features={"action": PolicyFeature(FeatureType.ACTION, (14,))},
        chunk_size=50,
        n_action_steps=50,
        num_inference_steps=2,
        normalization_mapping={
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        },
    )
    pi.PI0Policy(config).save_pretrained(tmp_path)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[PAD]": 0, "[UNK]": 1}, unk_token="[UNK]")),
        pad_token="[PAD]",
        unk_token="[UNK]",
    )
    tokenizer.save_pretrained(tmp_path / "tokenizer")
    stats = {
        k: {"mean": torch.ones(14), "std": torch.full((14,), 2.0)}
        for k in ("observation.state", "action")
    }
    with monkeypatch.context() as m:
        m.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kw: tokenizer)
        for processor in make_pi0_pre_post_processors(config, dataset_stats=stats):
            processor.save_pretrained(tmp_path)
    cfg = OmegaConf.create(
        {
            "model_path": str(tmp_path),
            "tokenizer_path": str(tmp_path / "tokenizer"),
            "precision": "bf16",
        }
    )
    g = build_dsrl_generator(
        "robotwin",
        model_type="pi0",
        model_cfg=cfg,
        env_backend=SimpleNamespace(generator_kind="native"),
    )
    assert not any(p.requires_grad for p in g.policy.parameters())
    obs = {
        "states": torch.rand(2, 14),
        "task_descriptions": ["move", "open"],
        "pixels": {
            k: torch.randint(256, (2, 32, 32, 3), dtype=torch.uint8) for k in ENV_CAMERA_KEYS
        },
    }
    prefix = g.obs_to_prefix(obs)
    state = g.prefix_to_dsrl_state(prefix)
    assert state.shape == (2, g.get_dsrl_state_dim()) == (2, 78)
    torch.testing.assert_close(state[:, -14:], obs["states"])
    torch.testing.assert_close(prefix["state"][:, :14], (obs["states"] - 1) / 2)
    noise = torch.randn(2, 50, 32)
    out = g.prefix_to_action_chunks(prefix, policy_noise=noise)
    batch = g.preprocessor(g.model_io_adapter.preprocess_observation(obs))
    expected = g.postprocessor(g.policy.predict_action_chunk(batch, noise=noise))
    assert out.shape == (2, 50, 14)
    torch.testing.assert_close(out, expected)

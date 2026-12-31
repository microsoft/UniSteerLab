import pytest
from safetensors.torch import load_file, save_file
import torch
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.policies.pi0 import modeling_pi0 as pi
from lerobot.policies.pi0.processor_pi0 import make_pi0_pre_post_processors
from omegaconf import OmegaConf
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from src.envs import get_model_io_adapter
from src.models.embodiment.pi0 import get_model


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
    inputs = {
        k: PolicyFeature(FeatureType.VISUAL, (3, 32, 32))
        for k in ("observation.images.image", "observation.images.image2")
    }
    inputs["observation.state"] = PolicyFeature(FeatureType.STATE, (8,))
    config = pi.PI0Config(
        device="cpu",
        image_resolution=(32, 32),
        input_features=inputs,
        output_features={"action": PolicyFeature(FeatureType.ACTION, (7,))},
        empty_cameras=1,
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
    with monkeypatch.context() as m:
        m.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kw: tokenizer)
        for processor in make_pi0_pre_post_processors(config):
            processor.save_pretrained(tmp_path)
    path = tmp_path / "model.safetensors"
    weights = load_file(path)
    for name, width in (
        ("normalize_targets.buffer_action", 7),
        ("unnormalize_outputs.buffer_action", 7),
        ("normalize_inputs.buffer_observation_state", 8),
    ):
        weights[name + ".mean"] = torch.ones(width)
        weights[name + ".std"] = torch.full((width,), 2.0)
    save_file(weights, tmp_path / "legacy.safetensors")
    (tmp_path / "legacy.safetensors").replace(path)
    cfg = OmegaConf.create(
        dict(model_path=str(tmp_path), tokenizer_path=str(tmp_path / "tokenizer"))
    )
    g = get_model(cfg, torch.float32)
    g.set_model_io_adapter(get_model_io_adapter("libero", "pi0", g.policy.config))
    assert not any(p.requires_grad for p in g.policy.parameters())
    obs = dict(
        states=torch.rand(2, 8),
        main_images=torch.randint(256, (2, 32, 32, 3), dtype=torch.uint8),
        wrist_images=torch.randint(256, (2, 32, 32, 3), dtype=torch.uint8),
        task_descriptions=["open", "move"],
    )
    ctx = g.encode_observation(obs)
    state = g.context_to_dsrl_state(ctx, obs, "pi0_pooled_proprio")
    assert state.shape == (2, g.get_dsrl_state_dim("pi0_pooled_proprio", 8)) == (2, 72)
    torch.testing.assert_close(state[:, -8:], obs["states"])
    torch.testing.assert_close(ctx["state"][:, :8], (obs["states"] - 1) / 2)
    noise = torch.randn(2, 50, 32)
    out = g.context_to_action_chunks(ctx, noise)
    batch = g._preprocess_obs_batch(obs, device=torch.device("cpu"))
    expected = g.policy.predict_action_chunk(batch, noise=noise)
    torch.testing.assert_close(out, g.normalized_action_chunks_to_env(expected))
    assert out.shape == (2, 50, 7)
    with pytest.raises(ValueError, match="proprio_dim"):
        g.get_dsrl_state_dim("pi0_pooled_proprio")

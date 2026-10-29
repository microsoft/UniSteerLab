"""CPU checks for fresh PPO math, inference receipts, complete-round service and resume."""
from __future__ import annotations

import ast
import copy
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import msgpack
import numpy as np
import torch
from omegaconf import OmegaConf
from flask import Flask

from src.agent.dsrl_actor_agent import DSRLActorAgent
from src.tool.dsrl_train_server import DSRLTrainService, DSRLServerConfig
from src.tool.inference_server import InferenceServer
from src.tool.ppo_rollout import record_ppo_receipt, attach_ppo_receipts, decision_key
from src.trainer.PPOTrainer import PPOTrainer, gaussian_statistics, ppo_policy_loss, episode_targets
from src.trainer.SACTrainer import build_noise_rl_trainer
from src.debug.smoke_unisteer_pipeline import _make_inference_shell, _write_synthetic_rollout


def config():
    return OmegaConf.create({
        "seed": 42, "device": "cpu", "dsrl": {
            "trainer": "nsl_ppo", "device": "cpu", "state_dim": 5, "noise_action_dim": 2,
            "pixel_height": 64, "pixel_width": 64, "pixel_channels": 6,
            "actor_hidden_dims": [16, 16], "cnn_features": [4, 4, 4, 4], "latent_dim": 8,
            "augmentation_padding": 0, "color_jitter": False, "aug_next": False,
            "dropout_rate": 0.0, "batch_size": 4, "ppo_update_epochs": 2,
            "value_hidden_dim": 16, "value_num_layers": 2,
        },
        "dsrl_server": {"reward_backend": "binary_success", "discount_horizon_steps": 1,
                        "use_first_episode_grad_steps": False, "num_initial_traj_collect": 0,
                        "rl_plot_metrics": True, "rl_log_freq": 100},
    })


def observation(index):
    rng = np.random.default_rng(index)
    return {"pixels": rng.integers(0, 256, (64, 64, 6, 1), dtype=np.uint8),
            "state": rng.normal(size=(5, 1)).astype(np.float32)}


def collect(trainer, root, episode_id, success, count, reset=False):
    path = root / episode_id
    path.mkdir()
    checkpoint = root / "collector.pt"
    trainer.save_checkpoint(checkpoint)
    agent = DSRLActorAgent(device="cpu")
    agent.load_checkpoint(checkpoint, expected_distribution="gaussian", expected_algorithm="nsl_ppo")
    server = object.__new__(InferenceServer)
    server.dsrl_actor = agent
    assert not server._should_initial_rollout_bypass_actor()
    steps, transitions = [], []
    for i in range(count):
        obs = observation(i)
        noise, info = agent.sample_noise_action(obs, temperature=1.0)
        record_ppo_receipt(root / "receipts", observation=obs, noise=noise, actor_info=info, policy_id=agent.runtime.policy_id)
        receipt = json.loads((root / "receipts" / f"{decision_key(obs['state'], noise)}.json").read_text())
        steps.append({"step_index": i, "state": obs["state"].reshape(-1).tolist(), "noise_action": noise.tolist()})
        transitions.append(dict(observation=obs, noise_action=noise, reward=float(success and not reset and i == count - 1),
                                mask=float(i != count - 1), discount=0.99, ppo=receipt))
    (path / "meta.json").write_text(json.dumps(dict(success=success, is_reset=reset)))
    (path / "dsrl_episode.msgpack").write_bytes(msgpack.packb(dict(request_id=episode_id, steps=steps), use_bin_type=True))
    attach_ppo_receipts(root / "receipts", [path])
    return path, dict(episode_id=episode_id, trajectory_success=success and not reset, transitions=transitions)


def simulator_functions():
    folder = Path('/path/to/ebai/eai-sim-rl-lerobot061/src/runners')
    scope = {"torch": torch, "np": np, "DistributedDataParallel": object,
             "predict_values": lambda model, states: model(states)}
    nodes = []
    for file, names in (("dsrl_ppo.py", {"compute_initial_gaussian_reference_kl"}),
                        ("dsrl_replay.py", {"prepare_gae_targets"})):
        tree = ast.parse((folder / file).read_text())
        # First prepare_gae_targets is the common ReplayBuffer implementation.
        found = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in names and node.name not in found:
                nodes.append(node)
                found.add(node.name)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(folder), "exec"), scope)
    return scope


def check_math():
    sim = simulator_functions()
    rewards, values = torch.tensor([0., 0., 1., 0., 0.]), torch.tensor([0.3, 0.4, 0.6, 0.7, 0.4])
    entries = [SimpleNamespace(state=values[i], next_state=values[i+1] if i not in (2, 4) else torch.tensor(0.),
                               done=i in (2, 4), reward=float(rewards[i]), returns=0., effective=True) for i in range(5)]
    buf = SimpleNamespace(effective_entries=lambda: entries, num_envs=1, env_queues=[entries])
    sim['prepare_gae_targets'](buf, value_model=lambda x: x, device=torch.device('cpu'), gamma=.99, gae_lambda=.95,
                               do_adv_norm=False, adv_norm_eps=1e-8, advantage_clip=3., gpu_timings=[])
    mc1, adv1 = episode_targets(rewards[:3], values[:3], gamma=.99, gae_lambda=.95)
    mc2, adv2 = episode_targets(rewards[3:], values[3:], gamma=.99, gae_lambda=.95)
    torch.testing.assert_close(torch.cat((adv1, adv2)), torch.tensor([e.advantage_raw for e in entries]))
    torch.testing.assert_close(mc1, torch.tensor([.99**2, .99, 1.]))
    torch.testing.assert_close(mc2, torch.zeros(2))
    mean = torch.tensor([[.2, -.3], [.4, .1]], requires_grad=True)
    logstd = torch.tensor([[-.2, .1], [.3, -.1]], requires_grad=True)
    noise = torch.tensor([[1.2, -.8], [-1., 1.5]])
    logp, entropy, mean_kl, std_kl = gaussian_statistics(mean, logstd, noise)
    distribution = torch.distributions.Independent(torch.distributions.Normal(mean, logstd.exp()), 1)
    torch.testing.assert_close(logp, distribution.log_prob(noise))
    torch.testing.assert_close(entropy, distribution.entropy() / 2)
    ref = sim['compute_initial_gaussian_reference_kl'](mean, logstd, reference_logstd=0.)
    torch.testing.assert_close((mean_kl + std_kl, mean_kl, std_kl), ref)
    old = logp.detach() - torch.log(torch.tensor([1.4, .6]))
    adv = torch.tensor([1., -1.])
    loss, ratio, _ = ppo_policy_loss(logp, old, adv, clip=.2, max_log_ratio=20.)
    torch.testing.assert_close(loss, torch.tensor(-.2))  # Both beneficial changes clip.
    grad = torch.autograd.grad(loss, (mean, logstd), retain_graph=True)
    assert all(torch.count_nonzero(g) == 0 for g in grad)
    unbounded, _, _ = ppo_policy_loss(logp, old, -adv, clip=.2, max_log_ratio=20.)
    assert torch.autograd.grad(unbounded, mean)[0].abs().sum() > 0


def rejects(call, text):
    try:
        call()
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        assert text in str(exc), str(exc)
    else:
        raise AssertionError(f"Expected rejection: {text}")


def check_pipeline(root, cfg):
    """Real /act and /rollout handlers, camera NPY loading and segment slicing; fake VLA only."""
    from src.agent.inference_agent import InferenceAgent
    fixture = OmegaConf.load('config/debug_unisteer_pipeline_smoke.yaml')
    fixture.output_dir = str(root / 'mixed')
    fixture.image_shape = [3, 64, 64]
    fixture.noise_action_dim = 2
    fixture.rollout_success = True
    fixture.dsrl_server.reward_backend = 'binary_success'
    rollout = _write_synthetic_rollout(fixture)
    trajectory = rollout / 'traj_000'
    primary, wrist = np.load(trajectory / 'primary.npy'), np.load(trajectory / 'wrist.npy')
    pixel_agent = object.__new__(InferenceAgent)
    pixel_agent.cfg = SimpleNamespace(use_wrist=True)
    observations = {
        i: dict(state=observation(i)['state'], pixels=pixel_agent.build_dsrl_pixels(
            image=torch.from_numpy(primary[i:i+1]), image_wrist=torch.from_numpy(wrist[i:i+1])))
        for i in range(len(primary))
    }
    trainer = PPOTrainer(cfg)
    # Exercise input dependence: zero output heads alone would conceal observation errors.
    with torch.no_grad():
        trainer.actor.policy.mean_head.weight.normal_(std=.02)
        trainer.actor.policy.log_std_head.weight.normal_(std=.01)
    initial = root / 'pipeline_init.pt'
    trainer.save_checkpoint(initial)
    actor = DSRLActorAgent(device='cpu')
    actor.load_checkpoint(initial, expected_algorithm='nsl_ppo')
    infer = _make_inference_shell(cfg=fixture, reward_server_url=None, unisteer_train_server_url='unused')
    infer.cfg.dsrl = SimpleNamespace(trainer='nsl_ppo')
    infer.dsrl_actor = actor
    infer.dsrl_actor_rollout_temperature = 1.0
    infer._ppo_receipt_dir = lambda: root/'pipeline_receipts'
    infer._decode_standard_observation = lambda payload: payload
    infer._parse_payload = lambda payload: payload
    infer.agent = SimpleNamespace(
        build_dsrl_observation=lambda index: observations[index], inference_chunk_size=50,
        inference_from_noise=lambda **kwargs: (np.zeros((50, 7), np.float32), {'action_pred_norm': np.zeros((50, 7))}))
    infer.inference_count = 0
    sidecar = trajectory / 'dsrl_episode.msgpack'
    payload = msgpack.unpackb(sidecar.read_bytes(), raw=False)
    app = Flask('ppo_pipeline')
    for step in payload['steps']:
        with app.test_request_context('/act_dsrl_full', method='POST', data=msgpack.packb({'index': step['step_index']})):
            response = infer.predict_action_dsrl_full()
        assert response.status_code == 200, response.get_data(as_text=True)
        meta = msgpack.unpackb(response.data, raw=False)['meta']
        step.update(state=meta['state'], noise_action=meta['noise_action'])
    sidecar.write_bytes(msgpack.packb(payload, use_bin_type=True))
    callbacks = []
    infer.set_rollout_callback(lambda **payload: callbacks.append(payload))
    with app.test_request_context('/rollout_complete', method='POST', json={
        'request_id': 'pipeline_round', 'trajectory_dir': str(rollout), 'success': True}):
        response = infer.handle_rollout_complete()
    assert response.status_code == 200, response.get_data(as_text=True)
    meta = callbacks[0]['meta']['meta']
    model_dirs, human_dirs = meta['dsrl_model_trajectory_dirs'], meta['dsrl_human_trajectory_dirs']
    assert len(model_dirs) == 2 and len(human_dirs) == 1
    cfg.dsrl_server.image_key = 'primary'
    cfg.dsrl_server.wrist_key = 'wrist'
    pixel_agent.build_dsrl_observation = lambda **kwargs: dict(
        state=np.zeros((5, 1), np.float32), pixels=pixel_agent.build_dsrl_pixels(image=kwargs['image'], image_wrist=kwargs['image_wrist']))
    service = DSRLTrainService(cfg, server_cfg=DSRLServerConfig.from_cfg(cfg, checkpoint_dir=str(root/'pipeline_server')),
                               inference_agent=pixel_agent)
    service.load_checkpoint(initial)
    result = service.train_mixed_rollout(model_traj_dirs=model_dirs, human_traj_dirs=human_dirs, request_id='pipeline_round')
    assert result['train_metrics']['actor_updates'] > 0
    assert result['train_metrics']['ratio_update0_abs_delta'] < 1e-5


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    check_math()
    cfg = config()
    trainer = build_noise_rl_trainer(cfg)
    with tempfile.TemporaryDirectory(prefix='nsl_ppo_smoke_') as directory:
        root = Path(directory)
        p1, ep1 = collect(trainer, root, "success", True, 4)
        p2, ep2 = collect(trainer, root, "failure", False, 3)
        init = root / 'initial.pt'
        trainer.save_checkpoint(init)
        broken = copy.deepcopy(ep1)
        broken['transitions'][0]['observation']['pixels'][0, 0, 4, 0] ^= 1
        rejects(lambda: trainer.train_round('bad', [broken]), 'observation mismatch')
        broken = copy.deepcopy(ep1)
        broken['transitions'][0]['ppo']['deterministic'] = True
        rejects(lambda: trainer.train_round('bad', [broken]), 'stochastic')
        broken = copy.deepcopy(ep1)
        broken['transitions'][0]['ppo']['old_logprob'] += 1
        rejects(lambda: trainer.train_round('bad', [broken]), 'log-prob mismatch')
        assert trainer.update_step == 0
        interrupted = PPOTrainer(cfg)
        interrupted.load_checkpoint(init)
        def interrupt_after_update(row):
            raise RuntimeError('synthetic interruption')
        rejects(lambda: interrupted.train_round('interrupted', [ep1, ep2], on_update=interrupt_after_update), 'synthetic interruption')
        rejects(lambda: interrupted.save_checkpoint(root/'partial.pt'), 'completed round boundary')
        rejects(lambda: interrupted.train_round('retry', [ep1, ep2]), 'interrupted')
        interrupted.load_checkpoint(init)
        assert interrupted.update_step == 0 and not interrupted._updating
        history = []
        seen = []
        original_obs = trainer._observations

        def observe(entries):
            seen.append([tuple(e['noise_action']) for e in entries])
            return original_obs(entries)

        with patch.object(trainer, '_observations', side_effect=observe), patch.object(trainer, '_prepare_round', wraps=trainer._prepare_round) as prepare:
            metrics = trainer.train_round('round1', [ep1, ep2], on_update=history.append)
        assert prepare.call_count == 1
        # First two calls prepare fixed targets; then two disjoint minibatches per epoch.
        expected = {tuple(t['noise_action']) for e in (ep1, ep2) for t in e['transitions']}
        for begin in (2, 4):
            used = seen[begin] + seen[begin+1]
            assert len(used) == len(set(used)) == 7 and set(used) == expected
        assert metrics['actor_updates'] == metrics['value_updates'] == 4
        assert metrics['samples_processed'] == 14 and trainer.replay_buffer.size == 0
        assert metrics['ratio_update0_abs_delta'] < 1e-6
        after = root / 'after.pt'
        trainer.save_checkpoint(after)
        assert trainer.train_round('round1', [ep1])['duplicate_round']
        rejects(lambda: trainer.train_round('renamed_round', [ep1]), 'previously consumed')
        stale = copy.deepcopy(ep1)
        stale['episode_id'] = 'stale'
        rejects(lambda: trainer.train_round('stale_round', [stale]), 'different policy')
        _, ep3 = collect(trainer, root, 'next_success', True, 5)
        expected_metrics = trainer.train_round('round2', [ep3])  # Success-only round is valid.
        expected_state = copy.deepcopy(trainer.state_dict())
        resumed = PPOTrainer(cfg)
        resumed.load_checkpoint(after)
        actual_metrics = resumed.train_round('round2', [ep3])
        for key in ('actor_loss', 'value_loss', 'entropy', 'reference_kl'):
            np.testing.assert_allclose(actual_metrics[key], expected_metrics[key], atol=1e-7)
        for key in ('actor', 'value_net', 'actor_opt', 'value_opt'):
            torch.testing.assert_close(resumed.state_dict()[key], expected_state[key])
        # A failure-only round also updates rather than waiting for split replay.
        _, failure_only = collect(resumed, root, 'all_failure', False, 1)
        assert resumed.train_round('round3', [failure_only])['actor_updates'] == 2

        service = DSRLTrainService(cfg, server_cfg=DSRLServerConfig.from_cfg(cfg, checkpoint_dir=str(root/'service')), inference_agent=object())
        service.load_checkpoint(init)
        service._load_traj_proprio_series = lambda _: np.zeros((10, 7), np.float32)
        service._load_traj_task_instruction = lambda _: 'synthetic'
        service._load_traj_raw_observation = lambda *args, **kwargs: observation(kwargs['step_index'])
        service._build_observation_from_raw = lambda raw: raw
        service._build_observation_from_explicit_state = lambda *, state, raw_observation: dict(
            pixels=raw_observation['pixels'], state=np.asarray(state, np.float32).reshape(5, 1))
        result = service.train_mixed_rollout(model_traj_dirs=[str(p1), str(p2)], human_traj_dirs=[], request_id='round1')
        assert result['train_metrics']['actor_updates'] == 4
        assert Path(result['train_metrics']['rl_metrics_csv']).exists()
        step = service.trainer.update_step
        service.load_checkpoint(result['checkpoint']['local'])
        repeated = service.train_mixed_rollout(model_traj_dirs=[str(p1), str(p2)], human_traj_dirs=[], request_id='round1')
        assert repeated['train_metrics']['duplicate_round'] and service.trainer.update_step == step
        rejects(lambda: service._run_updates(1), '/rollout_complete')
        rejects(lambda: service.bootstrap_from_rollout_root(str(root)), 'historical replay')
        _, reset = collect(service.trainer, root, 'reset', True, 2, reset=True)
        payload = service._build_episode_payload_from_rollout_dir(str(root/'reset'))
        assert not payload['trajectory_success'] and sum(t['reward'] for t in payload['transitions']) == 0
        agent = DSRLActorAgent(device='cpu')
        agent.load_checkpoint(result['checkpoint']['local'], expected_algorithm='nsl_ppo')
        assert agent.runtime.policy_id == service.trainer.policy_id
        check_pipeline(root, cfg)
    print('NSL-PPO smoke passed: simulator GAE/KL, joint logprob/clipping, exact-input receipts, fresh batches, round service, resume and duplicate handling')


if __name__ == '__main__':
    main()

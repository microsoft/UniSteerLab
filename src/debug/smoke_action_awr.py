"""Exercise action AWR math, real trajectory IO, server callbacks and exact resume on CPU."""
from __future__ import annotations

import copy
import argparse
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from flask import Flask
import msgpack
import numpy as np
from omegaconf import OmegaConf
import torch
from torch import nn
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK

from src.agent.inference_agent import InferenceAgent
from src.model.OpenPi.pi05_original import build_pi05_config
from src.tool.action_awr_rollout import adapter_identity, attach_action_records, record_prediction
from src.tool.inference_server import InferenceServer
from src.tool.train_server import TrainControlServer
from src.trainer.ActionExpertAWRTrainer import ActionExpertAWRTrainer, ActionFlowLoss, ActionSample
from src.trainer.online import build_online_trainer
from src.debug.smoke_unisteer_pipeline import _write_synthetic_rollout


class TinyFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(train_expert_only=False)
        self.paligemma_with_expert = nn.Module()
        self.paligemma_with_expert.paligemma = nn.Linear(1, 4)
        self.paligemma_with_expert.paligemma.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=4))
        self.paligemma_with_expert.gemma_expert = nn.Linear(7, 7)
        for name in ('action_in_proj', 'action_out_proj', 'time_mlp_in', 'time_mlp_out'):
            setattr(self, name, nn.Linear(7, 7))

    def sample_noise(self, shape, device):
        return torch.randn(shape, device=device)

    def sample_time(self, count, device):
        return torch.rand(count, device=device)

    def forward(self, images, image_masks, tokens, masks, actions, noise, times):
        pred = self.paligemma_with_expert.gemma_expert(actions[..., :7])
        pred = self.action_out_proj(self.action_in_proj(pred))
        pred = pred + self.time_mlp_out(self.time_mlp_in(pred))
        return (pred - (noise[..., :7] - actions[..., :7])).square()


class TinyPolicy(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = TinyFlow()

    def _preprocess_images(self, batch):
        return [batch['image']], [torch.ones(len(batch['image']), dtype=bool)]

    def prepare_action(self, batch):
        return batch[ACTION]

    def forward(self, batch, reduction='mean'):
        actions = batch[ACTION]
        noise = self.model.sample_noise(actions.shape, actions.device)
        times = self.model.sample_time(len(actions), actions.device)
        losses = self.model.forward(*self._preprocess_images(batch), None, None, actions, noise, times)
        per_sample = losses.mean((1, 2))
        return (per_sample if reduction == 'none' else per_sample.mean()), {}

    def predict_action_chunk(self, batch, noise=None):
        if noise is None:
            noise = self.model.sample_noise((len(batch['image']), 50, 32), 'cpu')
        return noise[:, :, :7]


class TinyAdapter:
    def __init__(self, cfg, dataset_statistics, device):
        self.cfg, self.feature_stats = cfg, dataset_statistics
        self.policy_config = build_pi05_config(cfg, device=device)
        self.tokenizer_source = 'test-tokenizer'

    def load_policy(self, checkpoint_path):
        policy = TinyPolicy(self.policy_config)
        payload = None
        if checkpoint_path and Path(checkpoint_path).is_file():
            payload = torch.load(checkpoint_path, weights_only=False)
            policy.load_state_dict(payload['model'])
        return policy, payload

    def dsrl_internal_noise_dim(self):
        return 32

    def observation_to_model_batch(self, *, image, image_wrist, proprio, task_description):
        return dict(image=image, wrist=image_wrist, proprio=proprio,
                    **{OBS_LANGUAGE_TOKENS: torch.zeros(len(image), 1, dtype=torch.long),
                       OBS_LANGUAGE_ATTENTION_MASK: torch.ones(len(image), 1, dtype=bool)})

    def finetune_batch_to_model_batch(self, batch, *, dataset, include_action):
        result = self.observation_to_model_batch(image=batch['image_primary'][:, 0].permute(0, 3, 1, 2),
            image_wrist=batch['image_wrist'][:, 0].permute(0, 3, 1, 2),
            proprio=dataset.denormalize(batch['proprio'], norm_key='proprio'), task_description=batch['instruction'])
        if include_action:
            result[ACTION] = batch['action'].float()
        return result

    def extract_dsrl_state(self, policy, *, model_batch, raw_proprio):
        pixels = model_batch['image'].float().flatten(1).mean(1, keepdim=True) / 255.
        features = policy.model.paligemma_with_expert.paligemma(pixels)
        return torch.cat((raw_proprio.reshape(len(pixels), -1), features), dim=1)

    def postprocess_action(self, action):
        return action * 2 + 1  # Ensure stored targets remain normalized, not controller actions.


def rejects(call, contains):
    try:
        call()
    except (ValueError, RuntimeError, FileNotFoundError) as error:
        assert contains in str(error), str(error)
    else:
        raise AssertionError(f'Expected: {contains}')


def ddp_worker(rank, cfg, root):
    """Test an all-success rank alongside an all-failure rank using CPU DDP."""
    import torch.distributed as dist
    from datetime import timedelta
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=f'file://{root}/rendezvous', rank=rank,
                            world_size=2, timeout=timedelta(seconds=60))
    with patch('src.trainer.SFTTrainer.build_openpi_adapter', TinyAdapter), patch('torch.cuda.is_available', return_value=False):
        trainer = build_online_trainer(copy.deepcopy(cfg))
        success = trainer.replay_buffer.success_buffer.episodes[0][0]
        failure = trainer.replay_buffer.failure_buffer.episodes[0][0]
        trainer.multi_gpu = True
        trainer.world_size, trainer.global_rank = 2, rank
        trainer.model = torch.nn.parallel.DistributedDataParallel(trainer.base_model)
        trainer.value_model = torch.nn.parallel.DistributedDataParallel(trainer.value_net)
        trainer._sample = lambda: ([success if rank == 0 else failure] * 2,
                                    torch.tensor([rank == 0] * 2), 2)
        with patch.object(trainer.policy.model, 'sample_noise', side_effect=lambda shape, device: torch.zeros(shape, device=device)), \
             patch.object(trainer.policy.model, 'sample_time', side_effect=lambda count, device: torch.zeros(count, device=device)):
            metrics = trainer.update(2, 1)
        torch.save(dict(actor=trainer.policy.state_dict(), value=trainer.value_net.state_dict(), metrics=metrics),
                   Path(root) / f'ddp_rank{rank}.pt')
    dist.destroy_process_group()


def main():
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(prefix='action-awr-') as temporary:
        root = Path(temporary)
        data_cfg = OmegaConf.create(dict(output_dir=str(root/'rollouts'), seed=42, num_frames=12,
            image_shape=[3, 224, 224], action_dim=7, proprio_dim=7, noise_action_dim=32, rollout_success=True))
        rollout = _write_synthetic_rollout(data_cfg)
        stats = {kind: {key: [value] * 7 for key, value in
                 [('mean', 0.), ('std', 1.), ('min', -1.), ('max', 1.), ('q01', -1.), ('q99', 1.)]}
                 for kind in ['proprio', 'action']}
        stats['length'] = {'mean': 12., 'std': 0., 'min': 12., 'max': 12., 'q01': 12., 'q99': 12.}
        (rollout/'dataset_statistics_train.json').write_text(json.dumps(stats))
        cfg = OmegaConf.load('config/online_action_awr_openpi_pi05_insert_hard0802.yaml')
        cfg.log_dir = str(root/'training')
        cfg.resume_checkpoint_path = ''
        cfg.init_ckpt = 'test-init'
        cfg.device = 'cpu'
        cfg.awr.device = 'cpu'
        cfg.awr.batch_size = 4
        cfg.per_device_batch_size = 1
        cfg.awr.value_hidden_dim = 16
        cfg.awr.value_num_layers = 2
        cfg.data.finetune.data_path = [str(rollout/'traj_000')]
        cfg.data.finetune.stats_data_path = str(rollout)
        cfg.data.finetune.use_gripper_master = False
        cfg.data.finetune.force_regenerate_meta = True
        cfg.data.finetune.enable_image_cache = False

        with patch('src.trainer.SFTTrainer.build_openpi_adapter', TinyAdapter), patch('torch.cuda.is_available', return_value=False):
            trainer = build_online_trainer(cfg)
            assert isinstance(trainer, ActionExpertAWRTrainer)
            # Native inference records exactly its Gaussian sample and normalized predicted target.
            agent = object.__new__(InferenceAgent)
            agent.policy, agent.adapter = trainer.policy, trainer.adapter
            agent.device = torch.device('cpu')
            agent.inference_chunk_size = agent.horizon_steps = 50
            server = object.__new__(InferenceServer)
            server.cfg = cfg
            server.agent = agent
            server.inference_count = 0
            cfg.inference_checkpoint_path = 'test-init'
            cache = root/'receipts'
            server._action_record_dir = lambda: cache
            directory = rollout/'traj_000'
            primary, wrist = np.load(directory/'primary.npy'), np.load(directory/'wrist.npy')
            proprio = np.load(directory/'left_arm_poseuler_arm.npy')
            episode = msgpack.unpackb((directory/'dsrl_episode.msgpack').read_bytes(), raw=False)
            flask = Flask(__name__)
            for step in episode['steps']:
                i = step['step_index']
                inputs = dict(image=torch.from_numpy(primary[i:i+1]), image_wrist=torch.from_numpy(wrist[i:i+1]),
                              proprio=torch.from_numpy(proprio[i:i+1]), task_description=['debug task'])
                with flask.test_request_context(data=msgpack.packb({})):
                    with patch.object(server, '_decode_standard_observation', return_value={}), patch.object(server, '_parse_payload', return_value=inputs):
                        response = server.predict_action_dsrl_full()
                assert response.status_code == 200, response.data
                body = msgpack.unpackb(response.data, raw=False)
                assert len(body['meta']['noise_action']) == 1600
                target = np.asarray(body['meta']['noise_action']).reshape(50, 32)[:, :7]
                np.testing.assert_allclose(np.frombuffer(body['action'], np.float32).reshape(50, 7), target*2+1, atol=5e-7)
                step.update(state=body['meta']['state'], noise_action=body['meta']['noise_action'])
            (directory/'dsrl_episode.msgpack').write_bytes(msgpack.packb(episode))
            attach_action_records(cache, [directory])
            groups = server._partition_dsrl_training_trajs(rollout, [directory])
            assert len(groups['model_trajs']) == 2 and len(groups['human_trajs']) == 1
            before = {key: value.detach().clone() for key, value in trainer.policy.named_parameters()}
            kwargs = dict(model_traj_dirs=[str(p) for p in groups['model_trajs']],
                          human_traj_dirs=[str(p) for p in groups['human_trajs']], request_id='round0')
            checkpoint = trainer.train_on_rollout(str(rollout), **kwargs)
            assert Path(checkpoint).is_file()
            assert trainer.last_metrics['actor_updates'] > 0
            for name, parameter in trainer.policy.named_parameters():
                if not parameter.requires_grad:
                    torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
            assert any(not torch.equal(p, before[n]) for n, p in trainer.policy.named_parameters() if p.requires_grad)
            human_records = [sample for ep in trainer.replay_buffer.success_buffer.episodes for sample in ep if sample.source == 'human']
            assert human_records
            assert trainer._read_record(human_records[0].path)['action_mask'].sum() < 50
            assert trainer.train_on_rollout(str(rollout), **kwargs) == checkpoint

            # All-valid loss equals native, padding contributes no direct flow loss/gradient.
            record = trainer.replay_buffer.success_buffer.episodes[0][0]
            batch = trainer._policy_batch([record])
            batch['action_mask'][:] = True
            torch.manual_seed(77)
            expected = trainer.policy(batch, reduction='none')[0]
            torch.manual_seed(77)
            torch.testing.assert_close(trainer.base_model(batch), expected)
            batch[ACTION].requires_grad_()
            batch['action_mask'][:, 4:] = False
            trainer.base_model(batch).sum().backward()
            assert torch.count_nonzero(batch[ACTION].grad[:, 4:]) == 0

            # With deterministic flow draws, microbatching preserves the active-success mean.
            initial = copy.deepcopy(trainer.policy.state_dict())
            replay_rng = copy.deepcopy(trainer.replay_buffer.rng.bit_generator.state)
            value_initial = copy.deepcopy(trainer.value_net.state_dict())
            actor_opt = copy.deepcopy(trainer.action_optimizer.state_dict())
            value_opt = copy.deepcopy(trainer.value_opt.state_dict())
            with patch.object(trainer.policy.model, 'sample_noise', side_effect=lambda shape, device: torch.zeros(shape, device=device)), \
                 patch.object(trainer.policy.model, 'sample_time', side_effect=lambda count, device: torch.zeros(count, device=device)):
                trainer.update(1, 0)
                micro_grad = [p.grad.clone() for p in trainer.trainable_parameters]
                trainer.policy.load_state_dict(initial)
                trainer.value_net.load_state_dict(value_initial)
                trainer.action_optimizer.load_state_dict(actor_opt)
                trainer.value_opt.load_state_dict(value_opt)
                trainer.replay_buffer.rng.bit_generator.state = replay_rng
                trainer.cfg.per_device_batch_size = 4
                trainer.update(1, 0)
                for parameter, expected_grad in zip(trainer.trainable_parameters, micro_grad):
                    torch.testing.assert_close(parameter.grad, expected_grad, rtol=2e-5, atol=2e-7)
                trainer.cfg.per_device_batch_size = 1
            # Restore twice from disk and compare the next stochastic update, not just weights.
            cfg.inference_checkpoint_path = ''
            restored = build_online_trainer(copy.deepcopy(cfg))
            expected_metrics = restored.update(2, 1)
            expected_weights = copy.deepcopy(restored.policy.state_dict())
            expected_value = copy.deepcopy(restored.value_net.state_dict())
            restored2 = build_online_trainer(copy.deepcopy(cfg))
            actual_metrics = restored2.update(2, 1)
            for key in expected_weights:
                torch.testing.assert_close(restored2.policy.state_dict()[key], expected_weights[key], rtol=0, atol=0)
            for key in expected_value:
                torch.testing.assert_close(restored2.value_net.state_dict()[key], expected_value[key], rtol=0, atol=0)
            assert expected_metrics == actual_metrics
            rejects(lambda: restored2.train_on_rollout(str(rollout), **{**kwargs, 'request_id': 'renamed'}), 'already ingested')

            reference = build_online_trainer(copy.deepcopy(cfg))
            good = reference.replay_buffer.success_buffer.episodes[0][0]
            bad = reference.replay_buffer.failure_buffer.episodes[0][0]
            reference._sample = lambda: ([good, good, bad, bad], torch.tensor([True, True, False, False]), 2)
            with patch.object(reference.policy.model, 'sample_noise', side_effect=lambda shape, device: torch.zeros(shape, device=device)), \
                 patch.object(reference.policy.model, 'sample_time', side_effect=lambda count, device: torch.zeros(count, device=device)):
                reference.update(2, 1)
            torch.multiprocessing.spawn(ddp_worker, args=(cfg, str(root)), nprocs=2, join=True)
            for rank in range(2):
                distributed = torch.load(root / f'ddp_rank{rank}.pt', weights_only=False)
                for key, value in reference.policy.state_dict().items():
                    torch.testing.assert_close(distributed['actor'][key], value, rtol=2e-5, atol=2e-7)
                for key, value in reference.value_net.state_dict().items():
                    torch.testing.assert_close(distributed['value'][key], value, rtol=2e-5, atol=2e-7)

            # Existing SFT server delivers failures to Action AWR, keeps old SFT behavior.
            control = object.__new__(TrainControlServer)
            import threading
            control.cfg, control._lock, control._busy, control._last = cfg, threading.Lock(), False, {}
            with flask.test_request_context(json={'request_id':'failed', 'trajectory_dir':str(rollout), 'success':False}):
                with patch('src.tool.train_server.threading.Thread') as thread:
                    assert control.handle_rollout_complete().status_code == 202
                    assert thread.called
            control.cfg = OmegaConf.create({'online_trainer':'sft'})
            with flask.test_request_context(json={'trajectory_dir':str(rollout), 'success':False}):
                assert b'skipped' in control.handle_rollout_complete().data
    print('Action AWR smoke passed: native inputs/targets, mixed segmentation, human padding, frozen VLM, value/actor updates, exact resume, existing server')


def native_smoke(config_path):
    """Run the real frozen-VLM Pi05 checkpoint through inference, both losses and update."""
    torch.set_num_threads(4)
    cfg = OmegaConf.load(config_path)
    with tempfile.TemporaryDirectory(prefix='action-awr-native-') as temporary:
        root = Path(temporary)
        cfg.log_dir = str(root / 'training')
        cfg.auto_resume = False
        cfg.awr.batch_size = 2
        cfg.per_device_batch_size = 1
        cfg.data.finetune.enable_image_cache = False
        trainer = build_online_trainer(cfg)
        print('Native policy loaded', flush=True)
        agent = object.__new__(InferenceAgent)
        agent.policy, agent.adapter, agent.device = trainer.policy, trainer.adapter, trainer.device
        agent.horizon_steps = agent.inference_chunk_size = 50
        inputs = dict(image=torch.zeros(1, 3, 224, 224, dtype=torch.uint8),
                      image_wrist=torch.zeros(1, 3, 224, 224, dtype=torch.uint8),
                      proprio=torch.zeros(1, 7), task_description=['insert the object into the slot'])
        trainer.policy.eval()
        torch.manual_seed(314)
        expected, _ = agent.inference(**inputs)
        torch.manual_seed(314)
        actual, info = agent.inference(**inputs, record_action_awr=True)
        np.testing.assert_array_equal(actual, expected)
        key = record_prediction(root, inputs=inputs, info=info,
                                io_identity=trainer.io_identity, checkpoint=cfg.resume_checkpoint_path)
        sample = ActionSample(str(root / f'{key}.npz'), info['state'], 1., 1., 'model')
        batch = trainer._policy_batch([sample])
        trainer.model.train()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            torch.manual_seed(271)
            native_loss = trainer.policy(batch, reduction='none')[0]
            torch.manual_seed(271)
            wrapped_loss = trainer.model(batch)
        torch.testing.assert_close(wrapped_loss, native_loss, rtol=0, atol=0)
        # Partial human target: real native forward/backward, including BF16 input paths.
        batch['action_mask'][:, 7:] = False
        with torch.autocast('cuda', dtype=torch.bfloat16):
            partial = trainer.model(batch)
        partial.sum().backward()
        assert torch.isfinite(partial).all()
        assert all(p.grad is None for p in trainer.policy.parameters() if not p.requires_grad)
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in trainer.trainable_parameters)
        trainer.action_optimizer.zero_grad(set_to_none=True)
        trainer.replay_buffer.success_buffer.add_episode([sample])
        trainer.replay_buffer.failure_buffer.add_episode([ActionSample(sample.path, sample.state, 0., 0., 'model')])
        before = trainer.policy.model.action_out_proj.weight.detach().clone()
        metrics = trainer.update(1, 1)
        assert not torch.equal(before, trainer.policy.model.action_out_proj.weight)
        trainer.policy.eval()
        with torch.inference_mode():
            state_after = trainer.adapter.extract_dsrl_state(trainer.policy,
                model_batch=trainer.adapter.observation_to_model_batch(**inputs), raw_proprio=inputs['proprio'])
        np.testing.assert_array_equal(info['state'], state_after[0].float().cpu().numpy())
        assert all(p.grad is None for p in trainer.policy.parameters() if not p.requires_grad)
        print(f'Native Pi05 smoke passed: exact inference, native flow loss, human masking, BF16 backward, frozen features; {metrics}', flush=True)
        trainer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--native-config', help='Also validate a real local Pi05 checkpoint on GPU')
    args = parser.parse_args()
    if args.native_config:
        native_smoke(args.native_config)
    else:
        main()

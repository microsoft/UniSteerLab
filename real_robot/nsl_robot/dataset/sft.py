"""SFT data selection; model-specific formats meet the trainer here."""

from torch.utils.data import default_collate

from nsl_robot.config import cfg_get
from nsl_robot.dataset.dataset import FinetuneDataset
from nsl_robot.dataset.primitive_segments import PrimitiveSegmentDataset, WholeTaskDataset
from nsl_robot.dataset.sampling import FinetuneSampleDataset


def build_sft_dataset(cfg, *, policy_type, train):
    if cfg_get(cfg, "format", None) == "whole_task":
        return WholeTaskDataset(cfg, train=train)
    if cfg_get(cfg, "format", None) == "primitive_segments":
        return PrimitiveSegmentDataset(cfg, train=train)
    return FinetuneDataset(cfg, train=train)


def sft_sample_view(dataset, existing=None):
    if isinstance(dataset, PrimitiveSegmentDataset):
        return dataset
    if existing is None:
        return FinetuneSampleDataset(dataset)
    existing.rebuild_items()
    return existing


def sft_collator(dataset):
    return default_collate

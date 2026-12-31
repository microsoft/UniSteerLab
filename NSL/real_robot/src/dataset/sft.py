"""SFT data selection; model-specific formats meet the trainer here."""

from torch.utils.data import default_collate

from src.config import cfg_get
from src.dataset.dataset import FinetuneDataset
from src.dataset.primitive_segments import PrimitiveSegmentDataset, WholeTaskDataset
from src.dataset.sampling import FinetuneSampleDataset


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

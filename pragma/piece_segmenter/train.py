from chesscog.core.dataset.datasets import Datasets
from chesscog.core.dataset import build_dataset




modes = {Datasets.TRAIN, Datasets.VAL}
    if eval_on_train:
        dataset = build_dataset(cfg, Datasets.TRAIN)
        datasets = {mode: dataset for mode in modes}
    else:
        datasets = {mode: build_dataset(cfg, mode) for mode in modes}

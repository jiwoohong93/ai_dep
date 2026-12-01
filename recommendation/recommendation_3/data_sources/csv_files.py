import os

import pandas as pd

from data_sources import ROOT


def _read(path):
    path = path if os.path.isabs(path) else os.path.join(ROOT, path)
    return pd.read_csv(path, keep_default_na=False)


def load_train(cfg, sample_new=True):
    return _read(cfg["old"]), _read(cfg["new"])


def load_test(cfg):
    test = _read(cfg["test"])
    if "origin" not in test.columns:
        test["origin"] = cfg["name"]
    return test

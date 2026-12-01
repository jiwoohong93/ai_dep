import pandas as pd

from data_sources import LABEL_COL

# KLUE ynat 원래 레이블 -> 이 프로젝트 레이블 (정치 6 -> 0, 사회 2 -> 1, 경제 1 -> 2)
KLUE_TO_SECTION = {6: 0, 2: 1, 1: 2}


def load_klue_split(split):
    from datasets import load_dataset

    ds = load_dataset("klue/klue", "ynat")[split]
    df = pd.DataFrame({"title": ds["title"], LABEL_COL: ds["label"], "date": ds["date"]})
    df = df[df[LABEL_COL].isin(list(KLUE_TO_SECTION))].copy()
    df[LABEL_COL] = df[LABEL_COL].replace(KLUE_TO_SECTION)
    df["year"] = df["date"].str[:4].astype(int)
    return df.reset_index(drop=True)


def load_klue_train():
    """Replay 학습에 보조 데이터로 섞는 KLUE train (--klue_ratio)."""
    klue = load_klue_split("train").assign(origin="klue")
    print(f"[data:klue] train n={len(klue)} dist={klue[LABEL_COL].value_counts().to_dict()}")
    return klue


def load_train(cfg, sample_new=True):
    df = load_klue_split("train")
    old = df[df["year"].isin(cfg["old_years"])].reset_index(drop=True)
    new = df[df["year"].isin(cfg["new_years"])].reset_index(drop=True)
    return old, new


def load_test(cfg):
    return load_klue_split("validation").assign(origin="klue")

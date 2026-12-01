import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from data_sources import LABEL_COL


def split_val(df, val_size=0.15, seed=42):
    tr, va = train_test_split(df, test_size=val_size, random_state=seed, stratify=df[LABEL_COL])
    return tr.reset_index(drop=True), va.reset_index(drop=True)


def build_mixture(old_tr, new_tr, ratio=(1, 1), hard_pool=None, hard_boost=2,
                  balance_classes=False, seed=42):
    rng = np.random.RandomState(seed)
    a, b = ratio
    unit = min(len(old_tr) / a, len(new_tr) / b)
    n_old, n_new = int(unit * a), int(unit * b)

    old_s = old_tr.sample(n=min(n_old, len(old_tr)), random_state=seed)
    new_s = new_tr.sample(n=min(n_new, len(new_tr)), random_state=seed)

    if balance_classes:
        old_s = _balance(old_s, rng)
        new_s = _balance(new_s, rng)

    parts = [old_s, new_s]
    if hard_pool is not None and len(hard_pool) and hard_boost > 1:
        parts += [hard_pool] * (hard_boost - 1)

    mix = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed)
    print(f"[replay] mixture ratio={ratio} old={len(old_s)} new={len(new_s)} "
          f"hard_extra={sum(len(p) for p in parts[2:])} total={len(mix)}")
    print(f"[replay] mixture dist={mix[LABEL_COL].value_counts().to_dict()}")
    return mix.reset_index(drop=True)


def _balance(df, rng):
    n = df[LABEL_COL].value_counts().min()
    return pd.concat([g.sample(n=n, random_state=rng.randint(1 << 30))
                      for _, g in df.groupby(LABEL_COL)], ignore_index=True)


def predict_titles(model_path, df, batch_size=128, max_length=128):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path).eval()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)
    preds, texts = [], df["title"].astype(str).tolist()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i:i + batch_size], truncation=True, padding=True,
                      max_length=max_length, return_tensors="pt").to(dev)
            preds.append(model(**enc).logits.argmax(-1).cpu().numpy())
    return np.concatenate(preds)


def build_hard_pool(old_tr, old_model_path, new_model_path, boundary_only=True):
    """old_tr(학습 split)에서만 채굴하므로 validation / 테스트셋 누수가 없다."""
    po = predict_titles(old_model_path, old_tr)
    pn = predict_titles(new_model_path, old_tr)
    y = old_tr[LABEL_COL].values
    regressed = (po == y) & (pn != y)
    print(f"[replay] hard pool (old O -> new X on TRAIN): {regressed.sum()} / {len(old_tr)}")
    hard = old_tr[regressed].reset_index(drop=True).assign(_pn=pn[regressed])
    if boundary_only:
        # 사회(1) 와의 경계에서 생긴 오류만 사용
        hard = hard[(hard[LABEL_COL] == 1) | (hard["_pn"] == 1)]
    print(f"[replay] hard pool by (true->newpred): {hard.groupby([LABEL_COL, '_pn']).size().to_dict()}")
    return hard.drop(columns="_pn").reset_index(drop=True)


_BODY_DROP = re.compile(
    r"^\s*(\[[^\]]{1,20}\]|\|.*|.*(사진은 기사와 무관|사진=|/사진|연합뉴스|뉴시스|기자\s*=).*|.*전달합니다\..*)\s*$")


def clean_body(text, n_chars=300):
    if not isinstance(text, str) or not text.strip():
        return ""
    lines = [ln for ln in text.splitlines() if ln.strip() and not _BODY_DROP.match(ln)]
    body = re.sub(r"\s+", " ", " ".join(lines)).strip()
    return body[:n_chars]


def add_body(df, n_chars=300, drop_prob=0.0, seed=42):
    df = df.copy()
    src = df["body"] if "body" in df.columns else pd.Series([""] * len(df), index=df.index)
    df["body"] = src.apply(lambda x: clean_body(x, n_chars))
    if drop_prob > 0:
        mask = np.random.RandomState(seed).rand(len(df)) < drop_prob
        df.loc[mask, "body"] = ""
    print(f"[replay] body attached: {(df['body'] != '').mean():.2f} of {len(df)} rows")
    return df

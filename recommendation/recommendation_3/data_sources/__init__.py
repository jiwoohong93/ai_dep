import json
import os

LABEL_COL = "section"
LABELS = {0: "정치", 1: "사회", 2: "경제"}
REQUIRED = ["title", LABEL_COL]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(name_or_path):
    """'db' / 'klue' 같은 이름 또는 json 경로를 받아 설정을 읽는다."""
    path = name_or_path
    if not path.endswith(".json"):
        path = os.path.join(ROOT, "configs", "datasets", f"{name_or_path}.json")
    if not os.path.exists(path):
        hint = ""
        if os.path.basename(path) == "db.json":
            hint = " (configs/datasets/db.example.json 을 db.json 으로 복사해 내부 테이블명을 채우세요)"
        raise FileNotFoundError(f"데이터 설정 파일 없음: {path}{hint}")
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["name"] = os.path.splitext(os.path.basename(path))[0]
    return cfg


def _backend(cfg):
    src = cfg["source"]
    if src == "db":
        from data_sources import db as backend
    elif src == "klue":
        from data_sources import klue as backend
    elif src == "csv":
        from data_sources import csv_files as backend
    else:
        raise ValueError(f"알 수 없는 source: {src} (db / klue / csv)")
    return backend


def check_schema(df, where):
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"[{where}] 필수 컬럼 없음: {missing}")
    bad = set(df[LABEL_COL].unique()) - set(LABELS)
    if bad:
        raise ValueError(f"[{where}] section 값은 0/1/2 여야 함: {sorted(bad)}")
    if "body" not in df.columns:
        df = df.assign(body="")
    return df


def load_train_sources(cfg, sample_new=True):
    """Replay 학습용 (old, new) 두 DataFrame.

    old: 기존 모델이 이미 학습한 시기의 데이터 (테스트셋 행은 제외)
    new: 새로 반영할 시기의 데이터
    sample_new=False 이면 new 를 섹션별 샘플링하지 않고 전부 돌려준다.
    """
    old, new = _backend(cfg).load_train(cfg, sample_new=sample_new)
    old = check_schema(old, f"{cfg['name']}:old").assign(origin="old")
    new = check_schema(new, f"{cfg['name']}:new").assign(origin="new")
    print(f"[data:{cfg['name']}] old n={len(old)} dist={old[LABEL_COL].value_counts().to_dict()}")
    print(f"[data:{cfg['name']}] new n={len(new)} dist={new[LABEL_COL].value_counts().to_dict()}")
    return old, new


def load_test(cfg):
    """고정 테스트셋. origin 컬럼으로 출처별 성능을 나눠 볼 수 있다."""
    test = check_schema(_backend(cfg).load_test(cfg), f"{cfg['name']}:test")
    print(f"[data:{cfg['name']}] test n={len(test)} dist={test[LABEL_COL].value_counts().to_dict()} "
          f"origin={test['origin'].value_counts().to_dict()}")
    return test

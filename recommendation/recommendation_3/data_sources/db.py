import os

import pandas as pd
from sqlalchemy import create_engine, text

from data_sources import LABEL_COL, ROOT
from data_sources.klue import load_klue_split


def connect_to_db():
    import pymysql
    from dotenv import load_dotenv

    pymysql.install_as_MySQLdb()
    load_dotenv(os.path.join(ROOT, ".env"))
    keys = ["DB_USER", "DB_PASSWORD", "DB_HOST", "DB_NAME"]
    missing = [k for k in keys if not os.getenv(k)]
    if missing:
        raise RuntimeError(f".env 에 DB 접속 정보가 없음: {missing} (.env.example 참고)")
    engine = create_engine(
        f"mysql+mysqldb://{os.getenv('DB_USER')}:{os.getenv('DB_PASSWORD')}@"
        f"{os.getenv('DB_HOST')}:{int(os.getenv('DB_PORT', 3306))}/{os.getenv('DB_NAME')}?charset=utf8mb4"
    )
    return engine.connect()


def _read(conn, table, columns="*"):
    return pd.read_sql_query(text(f"SELECT {columns} FROM {table};"), conn)


def load_train(cfg, sample_new=True):
    conn = connect_to_db()
    t = cfg["tables"]

    # 기존 데이터에서 테스트셋 행 제거 (평가 누수 방지)
    old = _read(conn, t["old"])
    test_idx = set(_read(conn, t["test"], "idx")["idx"])
    before = len(old)
    old = old[~old["idx"].isin(test_idx)].copy()
    print(f"[data:db] 테스트셋 행 제거: {before} -> {len(old)} (제거 {before - len(old)}건)")

    new = _read(conn, t["new"])
    n = cfg.get("new_per_section")
    if sample_new and n:
        new = (new.groupby(LABEL_COL, group_keys=False)
                  .sample(n=n, random_state=cfg.get("new_sample_seed", 42))
                  .reset_index(drop=True))
        print(f"[data:db] new: section별 {n}건 샘플링 (seed={cfg.get('new_sample_seed', 42)})")
    return old, new


def load_test(cfg):
    """내부 테스트셋 + KLUE-TC validation (정치·사회·경제)."""
    conn = connect_to_db()
    test = _read(conn, cfg["tables"]["test"]).assign(origin="news2023")
    if cfg.get("test_add_klue", True):
        klue = load_klue_split("validation").assign(origin="klue")
        test = pd.concat([test, klue], ignore_index=True)
    return test

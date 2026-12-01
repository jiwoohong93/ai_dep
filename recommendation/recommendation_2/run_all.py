r"""노트북 2개를 iitp 커널로 실행하고, 결과가 기대값과 같은지 확인한다.

실행: iitp_env\Scripts\python run_all.py
노트북은 제자리에서 실행되어 결과가 저장된다. 시간 증가율은 실행마다 달라서 확인하지 않는다.
"""
import os
import sys

import nbformat
from nbclient import NotebookClient

ROOT = os.path.dirname(os.path.abspath(__file__))

# (폴더, 노트북, 출력에 나와야 하는 값)
CHECKS = [
    ("2026_FCA_movielens", "test_metrics.ipynb", {
        "추천 모형의 정확도 (%)": "88.04",
        "새로운 정책이 반영된 추천 모형의 정확도 (%)": "85.48",
        "모형의 공정성 (DP)": "0.0079",
    }),
    ("2026_FCA_leisure", "test_fair.ipynb", {
        "FCA 성공률": "0.9556",
        "FCA 남녀 차이": "0.0013",
    }),
]


def last_output(nb):
    for cell in reversed(nb.cells):
        for out in cell.get("outputs", []):
            text = out.get("text") or out.get("data", {}).get("text/plain")
            if text:
                return text if isinstance(text, str) else "".join(text)
    return ""


ok = True
for folder, name, expected in CHECKS:
    path = os.path.join(ROOT, folder, name)
    print(f"== {folder}/{name} 실행 중 ...", flush=True)
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, kernel_name="iitp", timeout=-1,
                   resources={"metadata": {"path": os.path.join(ROOT, folder)}}).execute()
    nbformat.write(nb, path)
    out = last_output(nb)
    print(out)
    for label, value in expected.items():
        hit = value in out
        ok &= hit
        print(f"   {'OK  ' if hit else 'FAIL'} {label}: {value}")
    print()

print("전부 기대값과 같다." if ok else "기대값과 다른 결과가 있다.")
sys.exit(0 if ok else 1)

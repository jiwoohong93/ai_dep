# 국민여가활동조사 2022 원시자료 → 사람 단위 csv
# 앞 6열: user_id, act_count, act_names, sensitive, age, region
# 뒤 18열: 참여자가 많은 상위 18개 활동의 참여 여부(0/1)
import numpy as np
import pandas as pd
import pyreadstat

raw, meta = pyreadstat.read_sav("data/2022 국민여가활동조사 원시자료.SAV")
labels = meta.column_names_to_labels

acts = [f"Q1_{j}" for j in range(1, 89)]
names = {c: labels[c].split(" - ")[1].split(") ", 1)[1].strip() for c in acts}

top18 = raw[acts].sum().sort_values(ascending=False).index[:18]

data = pd.DataFrame({
    "user_id":   np.arange(1, len(raw) + 1),
    "act_count": raw[acts].sum(axis=1).astype(int),
    "act_names": raw[acts].apply(lambda r: " | ".join(names[c] for c in acts if r[c] == 1), axis=1),
    "sensitive": (raw["DM1"] == 2).astype(int),      # 남 0, 여 1
    "age":       raw["DM2"].astype(int),
    "region":    raw["DM11"].astype(int),
})
for c in top18:
    data[f"act_{names[c]}"] = raw[c].astype(int)

data.to_csv("data/data_leisure.csv", index=False, encoding="utf-8-sig")
print(data.shape)
print(pd.DataFrame({"활동": [names[c] for c in top18],
                    "참여율": raw[top18].mean().round(3).values}).to_string())

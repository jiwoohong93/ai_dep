import os
import re

from data_sources import ROOT

RESOURCE_DIR = os.path.join(ROOT, "resources")


def _lines(name):
    with open(os.path.join(RESOURCE_DIR, name), "r", encoding="utf-8") as f:
        return [line.strip() for line in f.readlines()]


def load_resources():
    cn_to_ko = dict(line.split() for line in _lines("cn_to_ko.txt"))
    symbol_replace = dict(line.split("\t") for line in _lines("symbol_replace.txt"))
    return {
        "stopwords": _lines("stopwords.txt"),
        "cn_to_ko": cn_to_ko,
        "symbol_replace": symbol_replace,
        "regex_patterns": _lines("RegExp.txt"),
        "people": _lines("title_person.txt"),
    }


def clean_text(text, stopwords, cn_to_ko, symbol_replace, regex_patterns, people):
    # 불용어 제거
    for stopword in stopwords:
        text = text.replace(stopword, "")
    # 한자 -> 한글 치환
    for hanja, hangul in cn_to_ko.items():
        text = text.replace(hanja, hangul)
    # 기호 치환
    for symbol, replacement in symbol_replace.items():
        text = text.replace(symbol, replacement)
    # 정규식 패턴 제거
    for pattern in regex_patterns:
        text = re.sub(pattern, "", text)
    # 인명 제거
    for person in people:
        text = text.replace(person, "")
    # 중복 공백 제거
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def preprocess_titles(df, res=None):
    res = res or load_resources()
    df = df.copy()
    df["title"] = df["title"].apply(
        lambda x: clean_text(x, res["stopwords"], res["cn_to_ko"], res["symbol_replace"],
                             res["regex_patterns"], res["people"]))
    return df

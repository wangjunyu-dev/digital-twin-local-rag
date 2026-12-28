# -*- coding: utf-8 -*-
"""build_corpus.py — 把各来源的原始对话/记录，压成统一格式的语料块

输入：data/raw/*.jsonl，一行一条记录，字段至少要有
      {"source": 来源名, "date": 日期, "title": 标题, "text": 正文}
      （怎么从微信 / QQ / 聊天记录 / 相册里导出，属于各平台的私事，
        这里只约定出口格式，见 README「接入自己的数据」。）

处理：
  1. 清洗：NFKC 归一、去代理对字符、压缩空白
  2. 过滤：过短的块丢掉（<12 字没有检索价值）
  3. 按来源分桶 + 长度截断（每块上限 700–1200 字，太长会挤占上下文）
  4. 去重：同一来源内按正文前 60 字判重
  5. 统计：块数、总字数、各来源占比

用法：python build_corpus.py [data/raw] [corpus.jsonl]
"""
import glob
import json
import os
import re
import sys
import unicodedata
from collections import Counter

LIMITS = {                     # 每类来源的单块字数上限
    "手机照片": 1200,
    "微信": 900,
    "QQ": 900,
    "default": 700,
}
MIN_LEN = 12


def clean(s):
    s = unicodedata.normalize("NFKC", s or "")
    s = re.sub(r"[\ud800-\udfff]", "", s)      # 微信导出的非法代理对，不清会写不进 json
    return re.sub(r"\s+", " ", s).strip()


def load(raw_dir):
    rows = []
    for fp in sorted(glob.glob(os.path.join(raw_dir, "*.jsonl"))):
        name = os.path.basename(fp)[:-6]
        with open(fp, encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                d.setdefault("source", name)
                rows.append(d)
    return rows


def build(raw_dir, out_path):
    rows = load(raw_dir)
    chunks, seen = [], set()
    for d in rows:
        t = clean(d.get("text") or "")
        if len(t) < MIN_LEN:
            continue
        src = d.get("source") or "未知"
        limit = LIMITS.get(src, LIMITS["default"])
        key = (src, t[:60])
        if key in seen:
            continue
        seen.add(key)
        chunks.append({
            "source": src,
            "date": str(d.get("date") or "")[:10],
            "title": (d.get("title") or "")[:60],
            "text": t[:limit],
        })

    with open(out_path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    print("chunks:", len(chunks))
    print("总字数:", sum(len(c["text"]) for c in chunks))
    for k, v in Counter(c["source"] for c in chunks).most_common():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    raw = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "data", "raw")
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "corpus.jsonl")
    build(raw, out)

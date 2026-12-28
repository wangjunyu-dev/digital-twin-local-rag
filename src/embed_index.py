# -*- coding: utf-8 -*-
"""embed_index.py — 给语料块批量算向量，存成 emb.pkl

设计要点：
1. 断点续跑：emb.pkl 已存在时只补算缺的块（按 doc_id 比对），不整体重来。
2. 失败重试：单块最多重试 3 次，仍失败就跳过，不让一条脏数据卡住整批。
3. 并发：本地 Ollama 能吃 6 路并发，串行会慢一个数量级。
4. 落盘前先写 .tmp 再改名，进程被中断也不会留下半个坏文件。

用法：python embed_index.py [corpus.jsonl] [emb.pkl]
"""
import hashlib
import json
import os
import pickle
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = os.environ.get("OLLAMA_BASE", "http://127.0.0.1:11434") + "/api/embeddings"
MODEL = os.environ.get("PERSONA_EMBED", "nomic-embed-text")
WORKERS = int(os.environ.get("EMBED_WORKERS", "6"))


def doc_id(d):
    raw = "|".join(str(d.get(k) or "") for k in ("source", "date", "title", "text"))
    return hashlib.md5(raw.encode("utf-8", "ignore")).hexdigest()


def embed(text, retry=3):
    body = json.dumps({"model": MODEL, "prompt": text[:1200]}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    for _ in range(retry):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read())["embedding"]
        except Exception:
            time.sleep(1)
    return None


def build(corpus_path, out_path):
    docs = [json.loads(l) for l in open(corpus_path, encoding="utf-8") if l.strip()]
    done = {}
    if os.path.exists(out_path):
        try:
            for x in pickle.load(open(out_path, "rb")):
                done[doc_id(x["doc"])] = x["v"]
            print(f"已有向量 {len(done)} 条，将只补算缺的")
        except Exception as e:
            print("旧索引读不出来，整体重算：", e)

    todo = [(i, d) for i, d in enumerate(docs) if doc_id(d) not in done]
    print(f"待编码 {len(todo)} / {len(docs)}")
    t0 = time.time()
    if todo:
        def work(item):
            i, d = item
            return i, embed(d["text"])

        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            for n, (i, v) in enumerate(ex.map(work, todo), 1):
                if v:
                    done[doc_id(docs[i])] = v
                if n % 200 == 0:
                    print(f"{n}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
                if n % 1000 == 0:                     # 长任务的中途存档
                    _save(docs, done, out_path)

    _save(docs, done, out_path)
    print(f"已编码 {len(done)} / {len(docs)}，耗时 {round(time.time() - t0)} 秒 → {out_path}")


def _save(docs, done, out_path):
    payload = [{"doc": d, "v": done[doc_id(d)]} for d in docs if doc_id(d) in done]
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(payload, f)
    os.replace(tmp, out_path)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    corpus = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "corpus.jsonl")
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "emb.pkl")
    build(corpus, out)

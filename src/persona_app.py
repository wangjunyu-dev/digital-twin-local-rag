# -*- coding: utf-8 -*-
"""persona_app.py — 本地语料分身（检索 + 本地大模型生成）

做的事：把「我自己写过的字」切成块建索引，问题进来先检索、再把检索到的
原话喂给本地模型，让它用我本人的措辞回答。

零第三方依赖（只用标准库），推理走本机 Ollama，语料不出本机。

用法：
    python persona_app.py --build            # 重建索引（读 corpus.jsonl）
    python persona_app.py --ask "问题"       # 命令行问一句
    python persona_app.py --serve            # 起网页 http://127.0.0.1:7860

环境变量：
    PERSONA_CORPUS   语料路径，默认 ./corpus.jsonl
    PERSONA_CARD     人格卡路径，默认 ./persona_card.md
    PERSONA_MODEL    生成模型，默认 qwen2:7b-instruct
    PERSONA_EMBED    向量模型，默认 nomic-embed-text
    OLLAMA_BASE      默认 http://127.0.0.1:11434
"""
import argparse
import hashlib
import json
import math
import os
import pickle
import re
import sys
import unicodedata
import urllib.request
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BASE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.environ.get("PERSONA_CORPUS", os.path.join(BASE, "corpus.jsonl"))
CARD = os.environ.get("PERSONA_CARD", os.path.join(BASE, "persona_card.md"))
EMB = os.path.join(BASE, "emb.pkl")
MODEL = os.environ.get("PERSONA_MODEL", "qwen2:7b-instruct")
EMBED_MODEL = os.environ.get("PERSONA_EMBED", "nomic-embed-text")
OLLAMA_BASE = os.environ.get("OLLAMA_BASE", "http://127.0.0.1:11434")
OLLAMA_CHAT = OLLAMA_BASE + "/api/chat"
OLLAMA_EMB = OLLAMA_BASE + "/api/embeddings"

# 口语别名：问句里的口头说法 → 语料里的书面说法。
# 中文检索最难的一步就是"同义不同词"，这一步能明显提召回。
ALIAS = {
    "爸": "父辈", "父亲": "父辈", "老妈": "父辈", "父母": "父辈",
    "考研": "考研", "读研": "考研",
    "对象": "恋爱", "女朋友": "恋爱", "感情": "恋爱",
    "崩了": "烦", "难受": "烦",
    "选方向": "方向", "专业方向": "方向",
}

# 问句里的无信息成分，去掉再检索
STRIP = ["我该不该", "该不该", "我要不要", "要不要", "是不是", "我是不是", "我该",
         "会不会", "能不能", "有没有", "怎么办", "怎么样", "怎么", "为什么", "如何",
         "吗", "呢", "啊"]


def norm(s):
    """全角转半角、小写、去掉所有标点空白——中文检索按字符匹配，标点是噪声。"""
    s = unicodedata.normalize("NFKC", s or "").lower()
    return re.sub(r"[^\u4e00-\u9fff0-9a-z]+", "", s)


def grams(s):
    """中文按二元组切词：不引入分词器也能拿到接近词的效果。"""
    s = norm(s)
    if not s:
        return Counter()
    g = Counter()
    for i in range(len(s) - 1):
        g[s[i:i + 2]] += 1
    if len(s) == 1:
        g[s] += 1
    return g


def expand(q):
    add = [v for k, v in ALIAS.items() if k in q and v not in q]
    return q + (" " + " ".join(add) if add else "")


def clean_q(q):
    s = q
    for w in STRIP:
        s = s.replace(w, " ")
    return s.strip() or q


def doc_id(d):
    """块的稳定身份 = 内容哈希。
    不要用 text[:40] 当键：同一来源的块开头高度相似，会把上千块塌成一条。"""
    raw = "|".join(str(d.get(k) or "") for k in ("source", "date", "title", "text"))
    return hashlib.md5(raw.encode("utf-8", "ignore")).hexdigest()


class Index:
    """字面检索（IDF 加权 + 稀有词硬约束）与向量检索双通道。"""

    def __init__(self, path, emb_path=EMB):
        self.docs = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.docs.append(json.loads(line))
        self.pos = {doc_id(d): i for i, d in enumerate(self.docs)}
        self.tf = [grams(d["text"]) for d in self.docs]
        df = Counter()
        for t in self.tf:
            df.update(t.keys())
        n = len(self.docs)
        self.idf = {g: math.log(1 + (n - c + 0.5) / (c + 0.5)) for g, c in df.items()}
        self.df = df
        # 归一化后的向量，余弦相似度就是点积
        self.unit = []
        for t in self.tf:
            s = math.sqrt(sum(c * c for c in t.values())) or 1
            self.unit.append({g: c / s for g, c in t.items()})
        self.load_emb(emb_path)

    def load_emb(self, path):
        self.vecs, self.vec_docs, self.vnorm = None, None, None
        if not os.path.exists(path):
            return
        try:
            data = pickle.load(open(path, "rb"))
            self.vec_docs = [x["doc"] for x in data]
            self.vecs = [x["v"] for x in data]
            self.vnorm = [math.sqrt(sum(y * y for y in v)) or 1 for v in self.vecs]
            print(f"向量索引已加载：{len(self.vecs)} 块")
        except Exception as e:                        # 向量坏了不影响字面检索
            print("向量索引加载失败，退回字面检索：", e)
            self.vecs = None

    def embed_q(self, q):
        body = json.dumps({"model": EMBED_MODEL, "prompt": q}).encode()
        req = urllib.request.Request(OLLAMA_EMB, data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            v = json.loads(r.read())["embedding"]
        nv = math.sqrt(sum(x * x for x in v)) or 1
        return [x / nv for x in v]

    def vsearch(self, q, k=8):
        if not self.vecs:
            return []
        qv = self.embed_q(q)
        sims = [(sum(a * b for a, b in zip(qv, ev)) / en, i)
                for i, (ev, en) in enumerate(zip(self.vecs, self.vnorm))]
        sims.sort(reverse=True)
        return [(round(min(1.0, max(0.0, s)), 3), self.vec_docs[i]) for s, i in sims[:k]]

    def search(self, q, k=6):
        q = expand(clean_q(q))
        t = grams(q)
        n = len(self.docs)
        qset = {g for g in t if self.df.get(g, 0) <= 0.12 * n} or set(t)
        if not qset:
            return []
        # 硬约束：候选必须含"最稀有的那个词"，否则会被高频泛词带跑
        rare = max(qset, key=lambda g: self.idf.get(g, 0))
        must = {i for i, dv in enumerate(self.tf) if rare in dv}
        if len(must) < 3:
            must = set(range(n))
        scored = []
        for i in must:
            dv = self.tf[i]
            hit = qset & set(dv)
            if not hit:
                continue
            s = sum(self.idf.get(g, 0) for g in hit)
            s *= 1 + 0.08 * math.log(1 + sum(dv[g] for g in hit))   # 重复度轻微加权
            title = self.docs[i].get("title") or ""
            th = [g for g in qset if g in title]
            if th:
                s *= 1 + 0.15 * len(th)                            # 标题命中加权
            head = self.docs[i]["text"][:80]
            if any(k in head for k in ("你是一位", "你是我的", "请遵守", "提示词", "你是一个")):
                s *= 0.35                                          # 提示词残留压权重
            scored.append((s, i))
        scored.sort(reverse=True)
        top = scored[:k]
        mx = top[0][0] if top else 1
        return [(round(s / mx, 2), self.docs[i]) for s, i in top]

    def coverage(self, q, i):
        """这一个块覆盖了问句多少信息量（按 IDF 加权），用于判断"够不够格放行"。"""
        t = set(grams(expand(clean_q(q))))
        tot = sum(self.idf.get(g, 0) for g in t) or 1
        hit = [g for g in t if g in self.tf[i]]
        return sum(self.idf.get(g, 0) for g in hit) / tot


def tidy(s):
    """删掉模型爱加的 Markdown 和分段，控制在一到三句话。"""
    s = re.sub(r"[*#`>]+", "", s)
    s = re.sub(r"^\s*\d+[\.、)]\s*", "", s, flags=re.M)
    s = re.sub(r"^\s*[-—•]\s*", "", s, flags=re.M)
    s = s.replace("\n", " ")
    s = re.sub(r"\s{2,}", " ", s).strip()
    parts = re.split(r"(?<=[。！？!?])\s*", s)
    out = "".join(parts[:3]).strip()
    if len(out) > 150:
        cut = out[:150]
        i = max(cut.rfind("。"), cut.rfind("！"), cut.rfind("？"))
        out = cut[:i + 1] if i > 40 else cut[:cut.rfind("，")] + "。"
    return out.strip()


def ask_ollama(messages, temperature=0.75):
    body = json.dumps({"model": MODEL, "stream": False, "messages": messages,
                       "options": {"temperature": temperature, "num_ctx": 8192, "num_predict": 400}}).encode()
    req = urllib.request.Request(OLLAMA_CHAT, data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return tidy(json.loads(r.read())["message"]["content"].strip())


def build_messages(idx, q):
    lex = idx.search(q, 12)
    vec = idx.vsearch(q, 12) if idx.vecs else []
    pool = {}
    for s, d in lex:
        pool[doc_id(d)] = {"doc": d, "lex": s, "vec": 0.0}
    for s, d in vec:
        k = doc_id(d)
        if k in pool:
            pool[k]["vec"] = s
        else:
            pool[k] = {"doc": d, "lex": 0.0, "vec": s}

    scored = []
    for k, it in pool.items():
        try:
            cov = idx.coverage(q, idx.pos[k])
        except (KeyError, ValueError):
            cov = 0.0
        # 中文句向量余弦基线偏高（0.45–0.55），先减基线再当信号用
        v = max(0.0, (it["vec"] - 0.50) / 0.45)
        s = 0.35 * v + 0.65 * it["lex"]
        # 双通道都弱就不放行，避免"看起来相关"的块污染上下文
        if (cov >= 0.25 or it["lex"] >= 0.55) and (cov >= 0.15 or it["lex"] >= 0.40):
            scored.append((s, it["doc"]))
    scored.sort(key=lambda x: -x[0])

    # 同一来源 / 同一标题最多取 2 块，避免上下文被同一天的话占满
    mem, cnt, seen = [], Counter(), set()
    for s, d in scored:
        key = d["title"][:12]
        sig = d["text"][:24]
        if cnt[key] >= 2 or sig in seen:
            continue
        cnt[key] += 1
        seen.add(sig)
        mem.append((s, d))
        if len(mem) >= 6:
            break

    if mem:
        block = "\n".join(f"- [{d.get('date') or '—'}｜{d.get('source')}｜{d.get('title')}] {d['text'][:400]}"
                          for _, d in mem)
    else:
        block = "（没有直接相关的旧话，别硬凑，按人格卡判断并说明没细想过）"

    card = open(CARD, encoding="utf-8").read() if os.path.exists(CARD) else ""
    demo = ("示例（这才是我的语感，注意是一段话、不分点）：\n"
            "问：室友借钱一直不还，我该怎么开口？\n"
            "答：我这人最怕这种场面，会先要话术再去说。但又不能拖，越拖越僵，就直接挑个他不忙的时候说一句"
            "“上次那点钱我这周要用了”，不解释太多。\n")
    sys_p = (card + "\n\n" + demo +
             "\n你现在就是我本人，用微信回消息的方式说话：一到三句话，不分段，不列点，不用首先其次，不反问，不安慰。"
             "优先用下面检索到的“我原话”里的信息和措辞，可以带一句时间（比如“去年 5 月我就想过这个”），"
             "但不许编造没发生过的事。"
             "检索内容跟问题无关时，直接按人格卡判断，并说“这个我没细想过”。"
             "绝对不要复述我的背景、不要出现“你的背景：”这类栏目，直接说人话。")
    user_p = f"我过去说过 / 记录过的片段：\n{block}\n\n现在有人问我：{q}"
    return [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}], mem


PAGE = """<!doctype html><html lang="zh"><meta charset="utf-8">
<title>语料分身</title>
<style>
body{background:#0f1115;color:#e6e6e6;font-family:system-ui,-apple-system,"Microsoft YaHei";max-width:820px;margin:0 auto;padding:24px}
h1{font-size:20px;font-weight:600;margin:0 0 4px}.sub{color:#7b8290;font-size:12px;margin-bottom:18px}
#log{min-height:320px;border:1px solid #23262d;border-radius:10px;padding:14px;background:#14161b}
.m{margin:10px 0;line-height:1.65;white-space:pre-wrap;font-size:14px}
.me{color:#8ab4ff}.ai{color:#e8e8e8}
.hit{color:#6b7280;font-size:11px;margin-top:4px}
#q{width:100%;box-sizing:border-box;margin-top:12px;padding:10px;border-radius:8px;border:1px solid #2a2e37;background:#161920;color:#eee;font-size:14px}
button{margin-top:8px;padding:8px 18px;border-radius:8px;border:0;background:#3b6ef0;color:#fff;font-size:14px;cursor:pointer}
button:disabled{opacity:.5;cursor:default}
</style>
<h1>语料分身 <span style="color:#5b6270;font-size:12px">本地检索 + 本地模型</span></h1>
<div class="sub">语料在本机、检索在本机、生成在本机 · 依据会一并给出</div>
<div id="log"></div>
<input id="q" placeholder="问他点什么">
<div><button id="b">发送</button></div>
<script>
const log=document.getElementById('log'),q=document.getElementById('q'),b=document.getElementById('b');
function add(cls,txt){const d=document.createElement('div');d.className='m '+cls;d.textContent=txt;log.appendChild(d);log.scrollTop=log.scrollHeight;return d;}
async function send(){const t=q.value.trim();if(!t)return;q.value='';add('me','我：'+t);b.disabled=true;
 const w=add('ai','…');try{const r=await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({q:t})});
 const j=await r.json();w.textContent=j.answer||('出错：'+(j.error||'未知'));
 if(j.hits&&j.hits.length){const h=document.createElement('div');h.className='hit';h.textContent='依据：'+j.hits.join(' / ');w.appendChild(h);}}
 catch(e){w.textContent='请求失败：'+e}finally{b.disabled=false}}
b.onclick=send;q.addEventListener('keydown',e=>{if(e.key==='Enter')send()});
</script></html>"""


class Handler(BaseHTTPRequestHandler):
    idx = None

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        b = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE, "text/html; charset=utf-8")
        else:
            self._send(404, "{}")

    def do_POST(self):
        if self.path != "/api/ask":
            return self._send(404, "{}")
        try:
            n = int(self.headers.get("Content-Length") or 0)
            q = (json.loads(self.rfile.read(n) or b"{}").get("q") or "").strip()
            if not q:
                return self._send(400, json.dumps({"error": "空问题"}))
            msgs, hits = build_messages(self.idx, q)
            ans = ask_ollama(msgs)
            refs = [f"{d.get('date') or '—'}·{d.get('title', '')[:14]}" for _, d in hits[:3]]
            self._send(200, json.dumps({"answer": ans, "hits": refs}, ensure_ascii=False))
        except Exception as e:
            self._send(200, json.dumps({"error": str(e)[:300]}, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ask", help="问一句就退出")
    ap.add_argument("--serve", action="store_true", help="起本地网页")
    ap.add_argument("--build", action="store_true", help="重建向量索引 emb.pkl")
    args = ap.parse_args()

    if args.build:
        import embed_index
        embed_index.build(CORPUS, EMB)
        return

    idx = Index(CORPUS)
    print("语料块:", len(idx.docs))
    if args.ask:
        msgs, hits = build_messages(idx, args.ask)
        print("== 检索到的记忆 ==")
        for s, d in hits:
            print(f"  {s}  [{d.get('date')}｜{d.get('source')}｜{d.get('title')}] {d['text'][:80]}")
        print("\n== 答案 ==")
        print(ask_ollama(msgs))
        return

    Handler.idx = idx
    print("→ http://127.0.0.1:7860")
    ThreadingHTTPServer(("127.0.0.1", 7860), Handler).serve_forever()


if __name__ == "__main__":
    main()

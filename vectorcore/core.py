"""小狗向量库核心：集合/分块/本地向量化/余弦搜索/元数据过滤/SQLite 持久化。

诚实说明：本地 hash/TF-IDF 是词面向量，不是神经语义嵌入——同义词、跨语言
语义理解有限。想要真语义向量，请把集合建为 endpoint 模式，对接本地
OpenAI 兼容 /embeddings 服务（如 Ollama / LM Studio / vLLM）。
纯标准库实现，暴力余弦扫描（精确检索），适合个人/小规模知识库。
"""
import hashlib, json, math, os, re, sqlite3, time, urllib.request, urllib.error, uuid
from collections import Counter
from pathlib import Path

VERSION = "1.1.0"
DEFAULT_DIM = 256

class VectorError(Exception): pass
class EmbeddingError(VectorError): pass

# ---------- 分词 / 向量化 ----------
_TOKEN = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]")

def tokenize(text):
    """英文/数字按词，中文按单字+相邻双字（bigram 提升词面匹配）。"""
    text = (text or "").lower()
    toks, cjk = [], []
    for m in _TOKEN.finditer(text):
        t = m.group(0)
        toks.append(t)
        if "\u4e00" <= t <= "\u9fff":
            if cjk and m.start() == cjk[-1][1]:
                toks.append(cjk[-1][0] + t)
            cjk.append((t, m.end()))
        else:
            cjk = []
    return toks

def _bucket(token, dim):
    h = hashlib.md5(token.encode("utf-8")).digest()
    idx = int.from_bytes(h[:4], "little") % dim
    sign = 1.0 if h[4] % 2 == 0 else -1.0
    return idx, sign

def embed_local(text, dim=DEFAULT_DIM, idf=None):
    """哈希向量：TF（1+log）加权，可选 IDF 加权，L2 归一化。非神经嵌入。"""
    vec = [0.0] * dim
    for tok, cnt in Counter(tokenize(text)).items():
        idx, sign = _bucket(tok, dim)
        w = (1.0 + math.log(cnt))
        if idf is not None:
            w *= idf.get(tok, idf.get("__default__", 1.0))
        vec[idx] += sign * w
    return normalize(vec)

def normalize(vec):
    n = math.sqrt(sum(x * x for x in vec))
    return [x / n for x in vec] if n else list(vec)

def cosine(a, b):
    if len(a) != len(b):
        raise VectorError(f"向量维度不一致: {len(a)} vs {len(b)}")
    return sum(x * y for x, y in zip(a, b))  # 已归一化时即余弦；未归一化也单调等价于点积

def compute_idf(texts):
    df = Counter()
    for t in texts:
        for tok in set(tokenize(t)):
            df[tok] += 1
    n = max(len(texts), 1)
    idf = {tok: math.log((n + 1) / (c + 1)) + 1.0 for tok, c in df.items()}
    idf["__default__"] = math.log(n + 1) + 1.0
    return idf

def embed_endpoint(texts, base_url, model, api_key=None, timeout=30):
    """调用 OpenAI 兼容 POST {base_url}/embeddings。失败明确抛错，不假装成功。"""
    if not base_url or not model:
        raise EmbeddingError("endpoint 模式需要配置 base_url 与 model")
    url = base_url.rstrip("/") + "/embeddings"
    body = json.dumps({"model": model, "input": list(texts)}).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:300] if e.fp else ""
        raise EmbeddingError(f"embedding 端点 HTTP {e.code}: {detail}") from e
    except Exception as e:
        raise EmbeddingError(f"embedding 端点连接失败 ({url}): {e}") from e
    try:
        items = sorted(data["data"], key=lambda d: d.get("index", 0))
        vecs = [normalize([float(x) for x in it["embedding"]]) for it in items]
    except Exception as e:
        raise EmbeddingError(f"embedding 端点返回格式异常: {str(data)[:300]}") from e
    if len(vecs) != len(texts) or not vecs or not vecs[0]:
        raise EmbeddingError("embedding 端点返回数量/维度异常")
    return vecs

# ---------- 分块 ----------
def chunk_text(text, size=500, overlap=50, mode="length"):
    if size <= 0: raise VectorError("分块 size 必须 > 0")
    if overlap < 0 or overlap >= size: raise VectorError("overlap 必须满足 0 <= overlap < size")
    text = (text or "").strip()
    if not text: return []
    if mode == "paragraph":
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        chunks, cur = [], ""
        for p in paras:
            if len(p) > size:
                if cur: chunks.append(cur); cur = ""
                chunks.extend(chunk_text(p, size, overlap, "length"))
            elif cur and len(cur) + 2 + len(p) > size:
                chunks.append(cur); cur = p
            else:
                cur = f"{cur}\n\n{p}" if cur else p
        if cur: chunks.append(cur)
        return chunks
    if mode != "length": raise VectorError(f"未知分块模式: {mode}")
    if len(text) <= size: return [text]
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        # 尽量在句号/换行处断开（后 20% 窗口内）
        if end < len(text):
            cut = max(text.rfind(c, start + int(size * 0.8), end) for c in "。！？.!?\n")
            if cut > start: end = cut + 1
        chunks.append(text[start:end].strip())
        if end >= len(text): break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]

# ---------- 元数据过滤（搜索前预过滤，学 Qdrant payload filter） ----------
def match_filter(metadata, spec):
    if not spec: return True
    for key, cond in spec.items():
        if key == "$or":
            if not any(match_filter(metadata, s) for s in cond): return False
            continue
        if key == "$and":
            if not all(match_filter(metadata, s) for s in cond): return False
            continue
        if key == "$not":
            if match_filter(metadata, cond): return False
            continue
        val = metadata.get(key)
        if isinstance(cond, dict):
            for op, want in cond.items():
                if op == "$eq" and val != want: return False
                elif op == "$ne" and val == want: return False
                elif op == "$in" and val not in want: return False
                elif op == "$contains":
                    if isinstance(val, (list, tuple)):
                        if want not in val: return False
                    elif isinstance(val, str):
                        if str(want) not in val: return False
                    else: return False
                elif op in ("$gt", "$gte", "$lt", "$lte"):
                    if not isinstance(val, (int, float)) or isinstance(val, bool): return False
                    if op == "$gt" and not val > want: return False
                    if op == "$gte" and not val >= want: return False
                    if op == "$lt" and not val < want: return False
                    if op == "$lte" and not val <= want: return False
                elif op == "$exists" and ((key in metadata) != bool(want)): return False
                elif op not in ("$eq","$ne","$in","$contains","$gt","$gte","$lt","$lte","$exists"):
                    raise VectorError(f"未知过滤操作符: {op}")
        elif val != cond:
            return False
    return True

def parse_filter_expr(expr):
    """CLI: k=v 等值 / k~=v 包含 / k>=n k<=n k>n k<n 数值比较（多条逗号分隔为 AND）。"""
    spec = {}
    for part in [p.strip() for p in (expr or "").split(",") if p.strip()]:
        m = re.match(r"^([^=~<>]+)(~=|>=|<=|>|<|=)(.*)$", part)
        if not m: raise VectorError(f"过滤表达式无法解析: {part}（例 cat=笔记,score>=3）")
        k, op, v = m.group(1).strip(), m.group(2), m.group(3).strip()
        if op in (">=", "<=", ">", "<"):
            try: v = float(v)
            except ValueError: raise VectorError(f"数值过滤需要数字: {part}")
            spec[k] = {"$gte" if op == ">=" else "$lte" if op == "<=" else "$gt" if op == ">" else "$lt": v}
        elif op == "~=":
            spec[k] = {"$contains": v}
        else:
            spec[k] = v
    return spec

# ---------- 存储 ----------
def default_home():
    return Path(os.environ.get("PUPPY_VECTOR_HOME") or Path.home() / ".puppy-vector")

class VectorStore:
    def __init__(self, home=None):
        self.home = Path(home) if home else default_home()
        self.home.mkdir(parents=True, exist_ok=True)
        self.db_path = self.home / "vector.db"
        self.db = sqlite3.connect(str(self.db_path))
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS collections(
          name TEXT PRIMARY KEY, dim INTEGER, method TEXT, config TEXT, created REAL);
        CREATE TABLE IF NOT EXISTS points(
          id TEXT, collection TEXT, text TEXT, metadata TEXT, vector TEXT, created REAL,
          PRIMARY KEY(collection, id));
        CREATE INDEX IF NOT EXISTS idx_points_coll ON points(collection);
        """)
        self.db.commit()

    def close(self): self.db.close()
    def __enter__(self): return self
    def __exit__(self, *a): self.close()

    # 集合管理
    def create_collection(self, name, dim=DEFAULT_DIM, method="tfidf",
                          endpoint_url=None, model=None, api_key_env=None):
        name = (name or "").strip()
        if not name: raise VectorError("集合名不能为空")
        if method not in ("hash", "tfidf", "endpoint"): raise VectorError(f"未知向量化方法: {method}")
        if method == "endpoint" and not (endpoint_url and model):
            raise VectorError("endpoint 集合需要 endpoint_url 与 model")
        if self.get_collection(name): raise VectorError(f"集合已存在: {name}")
        cfg = {"endpoint_url": endpoint_url, "model": model, "api_key_env": api_key_env}
        self.db.execute("INSERT INTO collections VALUES(?,?,?,?,?)",
                        (name, int(dim) if method != "endpoint" else 0, method, json.dumps(cfg), time.time()))
        self.db.commit()
        return self.get_collection(name)

    def get_collection(self, name):
        r = self.db.execute("SELECT * FROM collections WHERE name=?", (name,)).fetchone()
        if not r: return None
        d = dict(r); d["config"] = json.loads(d["config"] or "{}")
        d["count"] = self.db.execute("SELECT COUNT(*) FROM points WHERE collection=?", (name,)).fetchone()[0]
        return d

    def require(self, name):
        c = self.get_collection(name)
        if not c: raise VectorError(f"集合不存在: {name}（先 create）")
        return c

    def list_collections(self):
        names = [r[0] for r in self.db.execute("SELECT name FROM collections ORDER BY name")]
        return [self.get_collection(n) for n in names]

    def delete_collection(self, name):
        self.require(name)
        self.db.execute("DELETE FROM points WHERE collection=?", (name,))
        self.db.execute("DELETE FROM collections WHERE name=?", (name,))
        self.db.commit()

    def stats(self, name=None):
        if name:
            c = self.require(name)
            rows = self.db.execute("SELECT text, metadata FROM points WHERE collection=?", (name,)).fetchall()
            keys = Counter()
            for r in rows: keys.update(json.loads(r["metadata"] or "{}").keys())
            return {**{k: c[k] for k in ("name", "dim", "method", "count")},
                    "avg_text_len": round(sum(len(r["text"]) for r in rows) / len(rows), 1) if rows else 0,
                    "metadata_keys": dict(keys)}
        return {"collections": len(self.list_collections()),
                "points": self.db.execute("SELECT COUNT(*) FROM points").fetchone()[0],
                "db_path": str(self.db_path),
                "db_bytes": self.db_path.stat().st_size if self.db_path.exists() else 0}

    # 向量化调度
    def _embed(self, coll, texts):
        if coll["method"] == "endpoint":
            cfg = coll["config"]
            key = os.environ.get(cfg["api_key_env"]) if cfg.get("api_key_env") else None
            vecs = embed_endpoint(texts, cfg.get("endpoint_url"), cfg.get("model"), key)
            if coll["dim"] and vecs and len(vecs[0]) != coll["dim"]:
                raise VectorError(f"端点向量维度 {len(vecs[0])} 与集合维度 {coll['dim']} 不一致")
            if not coll["dim"] and vecs:
                self.db.execute("UPDATE collections SET dim=? WHERE name=?", (len(vecs[0]), coll["name"]))
                self.db.commit(); coll["dim"] = len(vecs[0])
            return vecs
        return [embed_local(t, coll["dim"] or DEFAULT_DIM) for t in texts]

    # 入库
    def add(self, collection, text, metadata=None, point_id=None, chunk=False,
            chunk_size=500, chunk_overlap=50, chunk_mode="length"):
        coll = self.require(collection)
        pieces = chunk_text(text, chunk_size, chunk_overlap, chunk_mode) if chunk else [text]
        pieces = [p for p in pieces if p and p.strip()]
        if not pieces: raise VectorError("文本为空，无法入库")
        vecs = self._embed(coll, pieces)
        ids = []
        for i, (piece, vec) in enumerate(zip(pieces, vecs)):
            pid = point_id if (point_id and len(pieces) == 1) else (
                f"{point_id}#{i}" if point_id else uuid.uuid4().hex[:16])
            meta = dict(metadata or {})
            if len(pieces) > 1: meta.setdefault("chunk_index", i); meta.setdefault("chunk_total", len(pieces))
            self.db.execute("INSERT OR REPLACE INTO points VALUES(?,?,?,?,?,?)",
                            (pid, collection, piece, json.dumps(meta, ensure_ascii=False),
                             json.dumps(vec), time.time()))
            ids.append(pid)
        self.db.commit()
        return ids

    def add_many(self, collection, items, chunk=False, **kw):
        """items: [str] 或 [{text, metadata, id}]，批量入库。"""
        ids = []
        for it in items:
            if isinstance(it, str): it = {"text": it}
            ids.extend(self.add(collection, it["text"], it.get("metadata"), it.get("id"),
                                chunk=chunk, **kw))
        return ids

    def add_files(self, collection, paths, chunk=True, **kw):
        ids, errors = [], []
        for p in paths:
            try:
                text = Path(p).read_text(encoding="utf-8", errors="strict")
                ids.extend(self.add(collection, text, {"source": str(p), "filename": Path(p).name},
                                    chunk=chunk, **kw))
            except Exception as e:
                errors.append({"file": str(p), "error": str(e)})
        return {"ids": ids, "errors": errors}

    def delete_point(self, collection, point_id):
        self.require(collection)
        cur = self.db.execute("DELETE FROM points WHERE collection=? AND id=?", (collection, point_id))
        self.db.commit()
        return cur.rowcount > 0

    def list_points(self, collection, limit=20, offset=0, filter_spec=None):
        self.require(collection)
        rows = self.db.execute("SELECT * FROM points WHERE collection=? ORDER BY created, id",
                               (collection,)).fetchall()
        out = []
        for r in rows:
            meta = json.loads(r["metadata"] or "{}")
            if match_filter(meta, filter_spec):
                out.append({"id": r["id"], "text": r["text"], "metadata": meta})
        return out[offset:offset + limit]

    # 搜索：先元数据预过滤，再余弦排序；hybrid=BM25+向量 RRF 融合，mmr=多样性重排
    def search(self, collection, query, top_k=5, threshold=None, filter_spec=None,
               hybrid=False, alpha=0.5, mmr_lambda=None):
        coll = self.require(collection)
        if top_k <= 0: raise VectorError("top_k 必须 > 0")
        rows = self.db.execute("SELECT * FROM points WHERE collection=?", (collection,)).fetchall()
        cands = []
        for r in rows:
            meta = json.loads(r["metadata"] or "{}")
            if match_filter(meta, filter_spec):
                cands.append((r, meta))
        if not cands: return []
        if coll["method"] == "tfidf":
            # TF-IDF 随语料变化，搜索时用当前语料 IDF 重算（小规模精确、诚实）
            idf = compute_idf([r["text"] for r, _ in cands] + [query])
            qv = embed_local(query, coll["dim"] or DEFAULT_DIM, idf)
            scored = [(cosine(qv, embed_local(r["text"], coll["dim"] or DEFAULT_DIM, idf)), r, m)
                      for r, m in cands]
        else:
            qv = self._embed(coll, [query])[0]
            scored = [(cosine(qv, json.loads(r["vector"])), r, m) for r, m in cands]
        scored.sort(key=lambda x: x[0], reverse=True)
        extra = {}
        if hybrid:
            if not (0.0 <= alpha <= 1.0): raise VectorError("alpha 须在 0-1（向量权重）")
            bm = bm25_scores(query, [r["text"] for _, r, _ in scored])
            vec_rank = {r["id"]: i + 1 for i, (_, r, _) in enumerate(scored)}
            bm_order = sorted(range(len(scored)), key=lambda i: bm[i], reverse=True)
            bm_rank = {scored[i][1]["id"]: rank + 1 for rank, i in enumerate(bm_order)}
            fused = []
            for (score, r, meta), b in zip(scored, bm):
                rrf = alpha / (60 + vec_rank[r["id"]]) + (1 - alpha) / (60 + bm_rank[r["id"]])
                extra[r["id"]] = {"vector_score": round(float(score), 6),
                                  "bm25_score": round(float(b), 6), "rrf_score": round(rrf, 8)}
                fused.append((rrf, r, meta))
            scored = sorted(fused, key=lambda x: x[0], reverse=True)
        if mmr_lambda is not None:
            if not (0.0 <= mmr_lambda <= 1.0): raise VectorError("mmr_lambda 须在 0-1")
            pool = scored[:max(top_k * 5, top_k)]
            vecs = {r["id"]: json.loads(r["vector"]) for _, r, _ in pool}
            # tfidf 集合存的是无 IDF 向量，MMR 相似度用存储向量近似（诚实标注见 README）
            picked, rest = [], list(pool)
            hi = max((s for s, _, _ in pool), default=1.0) or 1.0
            while rest and len(picked) < top_k:
                def mmr(item):
                    s, r, _ = item
                    red = max((cosine(vecs[r["id"]], vecs[p[1]["id"]]) for p in picked), default=0.0)
                    return mmr_lambda * (s / hi) - (1 - mmr_lambda) * red
                best = max(rest, key=mmr); picked.append(best); rest.remove(best)
            scored = picked
        out = []
        for score, r, meta in scored[:top_k]:
            if threshold is not None and not hybrid and score < threshold: continue
            item = {"id": r["id"], "score": round(float(score), 6),
                    "text": r["text"], "metadata": meta}
            item.update(extra.get(r["id"], {}))
            out.append(item)
        return out

    def dedupe(self, collection, threshold=0.98, apply=False, confirm=False):
        """找完全重复（规范化文本相同）与近重复（存储向量余弦>=threshold）组。
        默认只报告；apply 删每组保留首个之外的点，且必须 confirm=True，不静默删。"""
        self.require(collection)
        if not (0.5 <= threshold <= 1.0): raise VectorError("threshold 须在 0.5-1.0")
        rows = self.db.execute("SELECT * FROM points WHERE collection=? ORDER BY created, id",
                               (collection,)).fetchall()
        groups, used = [], set()
        for i, r in enumerate(rows):
            if r["id"] in used: continue
            norm = re.sub(r"\s+", " ", r["text"].strip().lower())
            vec = json.loads(r["vector"]); group = [r["id"]]
            for o in rows[i + 1:]:
                if o["id"] in used: continue
                onorm = re.sub(r"\s+", " ", o["text"].strip().lower())
                if onorm == norm or cosine(vec, json.loads(o["vector"])) >= threshold:
                    group.append(o["id"]); used.add(o["id"])
            if len(group) > 1:
                used.add(r["id"]); groups.append({"keep": group[0], "duplicates": group[1:]})
        removed = []
        if apply:
            if not confirm: raise VectorError("删除重复点需 confirm=True（CLI 加 --yes），默认不删")
            for g in groups:
                for pid in g["duplicates"]:
                    if self.delete_point(collection, pid): removed.append(pid)
        return {"groups": groups, "removed": removed, "applied": bool(apply)}

    # 导入导出
    def export_collection(self, collection, path=None):
        coll = self.require(collection)
        rows = self.db.execute("SELECT * FROM points WHERE collection=? ORDER BY created, id",
                               (collection,)).fetchall()
        data = {"format": "puppy-vector/1", "version": VERSION,
                "collection": {k: coll[k] for k in ("name", "dim", "method", "config")},
                "points": [{"id": r["id"], "text": r["text"],
                            "metadata": json.loads(r["metadata"] or "{}"),
                            "vector": json.loads(r["vector"])} for r in rows]}
        if path:
            Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return data

    def import_collection(self, data_or_path, new_name=None, overwrite=False):
        if isinstance(data_or_path, (str, Path)):
            data = json.loads(Path(data_or_path).read_text(encoding="utf-8"))
        else:
            data = data_or_path
        if data.get("format") != "puppy-vector/1":
            raise VectorError("不是 puppy-vector 导出文件（format 不匹配）")
        src = data["collection"]; name = new_name or src["name"]
        if self.get_collection(name):
            if not overwrite: raise VectorError(f"集合已存在: {name}（用 overwrite 或改名）")
            self.delete_collection(name)
        cfg = src.get("config") or {}
        self.create_collection(name, dim=src.get("dim") or DEFAULT_DIM, method=src.get("method", "tfidf"),
                               endpoint_url=cfg.get("endpoint_url"), model=cfg.get("model"),
                               api_key_env=cfg.get("api_key_env"))
        # endpoint 集合 create 时 dim 被置 0，恢复导出维度
        if src.get("dim"):
            self.db.execute("UPDATE collections SET dim=? WHERE name=?", (src["dim"], name))
        for p in data.get("points", []):
            vec = p.get("vector") or embed_local(p["text"], src.get("dim") or DEFAULT_DIM)
            self.db.execute("INSERT OR REPLACE INTO points VALUES(?,?,?,?,?,?)",
                            (p.get("id") or uuid.uuid4().hex[:16], name, p["text"],
                             json.dumps(p.get("metadata") or {}, ensure_ascii=False),
                             json.dumps(vec), time.time()))
        self.db.commit()
        return self.get_collection(name)

# ---- v1.1：BM25（学 Qdrant/Weaviate/Milvus 混合检索，公式为公开标准算法自写）----
def bm25_scores(query, texts, k1=1.5, b=0.75):
    """标准 BM25：IDF=log(1+(N-df+0.5)/(df+0.5))，词频饱和+文档长度归一。"""
    docs = [tokenize(t) for t in texts]
    if not docs: return []
    avg = sum(len(x) for x in docs) / len(docs) or 1.0
    df = Counter()
    for doc in docs:
        for tok in set(doc): df[tok] += 1
    q = Counter(tokenize(query)); n = len(docs); out = []
    for doc in docs:
        tf = Counter(doc); score = 0.0
        for tok, qc in q.items():
            if tok not in tf: continue
            idf = math.log(1 + (n - df[tok] + 0.5) / (df[tok] + 0.5))
            f = tf[tok]
            score += qc * idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(doc) / avg))
        out.append(score)
    return out

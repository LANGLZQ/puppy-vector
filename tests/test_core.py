import json, math, sys, tempfile, threading, unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vectorcore.core import (VectorStore, VectorError, EmbeddingError, chunk_text,
    embed_local, embed_endpoint, cosine, tokenize, match_filter, parse_filter_expr, compute_idf,
    bm25_scores)

class T(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = VectorStore(Path(self.tmp.name) / "data")
        self.store.create_collection("notes")
    def tearDown(self):
        self.store.close(); self.tmp.cleanup()

    # 分块
    def test_chunk_length_overlap(self):
        cs = chunk_text("a" * 1000, size=300, overlap=50)
        self.assertGreater(len(cs), 3); self.assertTrue(all(len(c) <= 300 for c in cs))
    def test_chunk_short_and_empty(self):
        self.assertEqual(chunk_text("短文本"), ["短文本"]); self.assertEqual(chunk_text("  "), [])
    def test_chunk_paragraph(self):
        cs = chunk_text("第一段内容。\n\n第二段内容。\n\n" + "长" * 600, size=200, mode="paragraph")
        self.assertGreaterEqual(len(cs), 3)
    def test_chunk_bad_params(self):
        with self.assertRaises(VectorError): chunk_text("x", size=10, overlap=10)

    # 向量化/相似度
    def test_tokenize_cjk_bigram(self):
        self.assertIn("向量", tokenize("向量库 search"))
    def test_embed_normalized_dim(self):
        v = embed_local("hello world 向量", dim=64)
        self.assertEqual(len(v), 64); self.assertAlmostEqual(math.sqrt(sum(x*x for x in v)), 1.0, places=6)
    def test_cosine_self_and_dim_mismatch(self):
        v = embed_local("小狗向量库")
        self.assertAlmostEqual(cosine(v, v), 1.0, places=6)
        with self.assertRaises(VectorError): cosine([1], [1, 2])
    def test_idf_rare_higher(self):
        idf = compute_idf(["common rare", "common other", "common third"])
        self.assertGreater(idf["rare"], idf["common"])

    # 集合管理
    def test_collection_crud_stats(self):
        self.assertEqual([c["name"] for c in self.store.list_collections()], ["notes"])
        with self.assertRaises(VectorError): self.store.create_collection("notes")
        self.store.add("notes", "一条笔记", {"cat": "日记"})
        st = self.store.stats("notes")
        self.assertEqual(st["count"], 1); self.assertIn("cat", st["metadata_keys"])
        self.store.delete_collection("notes")
        self.assertEqual(self.store.list_collections(), [])
    def test_missing_collection(self):
        with self.assertRaises(VectorError): self.store.add("nope", "x")
        with self.assertRaises(VectorError): self.store.search("nope", "x")

    # 搜索/过滤/阈值
    def _seed(self):
        self.store.add_many("notes", [
            {"text": "小狗喜欢在公园里跑步玩耍", "metadata": {"cat": "宠物", "score": 5, "tags": ["狗", "户外"]}},
            {"text": "向量数据库用余弦相似度做语义检索", "metadata": {"cat": "技术", "score": 9}},
            {"text": "今天做了红烧肉配米饭", "metadata": {"cat": "美食", "score": 3}},
        ])
    def test_search_ranks_relevant_first(self):
        self._seed()
        r = self.store.search("notes", "向量检索相似度", top_k=2)
        self.assertEqual(r[0]["metadata"]["cat"], "技术"); self.assertEqual(len(r), 2)
    def test_search_filter_eq_and_range(self):
        self._seed()
        r = self.store.search("notes", "小狗", filter_spec={"cat": "宠物"})
        self.assertTrue(all(x["metadata"]["cat"] == "宠物" for x in r))
        r2 = self.store.search("notes", "数据库", filter_spec={"score": {"$gte": 9}})
        self.assertEqual(len(r2), 1)
    def test_search_threshold(self):
        self._seed()
        self.assertEqual(self.store.search("notes", "完全无关的zzzqqq", threshold=0.99), [])
    def test_match_filter_ops(self):
        m = {"cat": "宠物", "score": 5, "tags": ["狗"]}
        self.assertTrue(match_filter(m, {"tags": {"$contains": "狗"}}))
        self.assertTrue(match_filter(m, {"cat": {"$contains": "宠"}}))
        self.assertTrue(match_filter(m, {"cat": {"$in": ["宠物", "技术"]}}))
        self.assertTrue(match_filter(m, {"$or": [{"cat": "技术"}, {"score": {"$gt": 3}}]}))
        self.assertFalse(match_filter(m, {"$not": {"cat": "宠物"}}))
        self.assertTrue(match_filter(m, {"missing": {"$exists": False}}))
    def test_parse_filter_expr(self):
        self.assertEqual(parse_filter_expr("cat=宠物,score>=3"), {"cat": "宠物", "score": {"$gte": 3.0}})
        self.assertEqual(parse_filter_expr("title~=狗"), {"title": {"$contains": "狗"}})
        with self.assertRaises(VectorError): parse_filter_expr("nonsense")

    # 持久化/导入导出/批量
    def test_persistence_reopen(self):
        self._seed(); self.store.close()
        self.store = VectorStore(Path(self.tmp.name) / "data")
        self.assertEqual(self.store.stats("notes")["count"], 3)
        self.assertTrue(self.store.search("notes", "公园跑步"))
    def test_export_import(self):
        self._seed()
        path = Path(self.tmp.name) / "out.json"
        data = self.store.export_collection("notes", path)
        self.assertEqual(len(data["points"]), 3)
        c = self.store.import_collection(path, new_name="copy")
        self.assertEqual(c["count"], 3)
        self.assertTrue(self.store.search("copy", "红烧肉"))
        with self.assertRaises(VectorError): self.store.import_collection(path)  # 同名冲突
    def test_import_bad_format(self):
        with self.assertRaises(VectorError): self.store.import_collection({"format": "x"})
    def test_add_files_and_errors(self):
        f1 = Path(self.tmp.name) / "a.txt"; f1.write_text("文件内容讲向量检索。" * 50, encoding="utf-8")
        r = self.store.add_files("notes", [f1, Path(self.tmp.name) / "missing.txt"], chunk_size=100)
        self.assertGreater(len(r["ids"]), 1); self.assertEqual(len(r["errors"]), 1)
        hit = self.store.search("notes", "向量检索", filter_spec={"filename": "a.txt"})
        self.assertTrue(hit)
    def test_add_chunk_and_upsert_and_delete_point(self):
        ids = self.store.add("notes", "段落内容。" * 200, chunk=True, chunk_size=100, chunk_overlap=10)
        self.assertGreater(len(ids), 1)
        self.store.add("notes", "固定id文本", point_id="fixed")
        self.store.add("notes", "固定id文本更新", point_id="fixed")
        pts = self.store.list_points("notes", limit=100, filter_spec={})
        self.assertEqual(sum(1 for p in pts if p["id"] == "fixed"), 1)
        self.assertTrue(self.store.delete_point("notes", "fixed"))
        self.assertFalse(self.store.delete_point("notes", "fixed"))
    def test_hash_method(self):
        self.store.create_collection("h", method="hash", dim=128)
        self.store.add_many("h", ["alpha beta gamma", "完全不同的内容xyz"])
        r = self.store.search("h", "alpha beta", top_k=1)
        self.assertIn("alpha", r[0]["text"])

    # endpoint：本地假服务真调用 + 失败明确报错
    def test_endpoint_ok_and_failure(self):
        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                data = [{"index": i, "embedding": [float(len(t)), 1.0, 0.0]} for i, t in enumerate(body["input"])]
                out = json.dumps({"data": data}).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)
            def log_message(self, *a): pass
        srv = HTTPServer(("127.0.0.1", 0), H); port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            vecs = embed_endpoint(["hello"], f"http://127.0.0.1:{port}/v1", "fake-model")
            self.assertEqual(len(vecs[0]), 3)
            self.store.create_collection("ep", method="endpoint",
                                         endpoint_url=f"http://127.0.0.1:{port}/v1", model="fake-model")
            self.store.add("ep", "hello world")
            self.assertEqual(self.store.get_collection("ep")["dim"], 3)
            self.assertTrue(self.store.search("ep", "hello"))
        finally:
            srv.shutdown()
        with self.assertRaises(EmbeddingError):
            embed_endpoint(["x"], "http://127.0.0.1:1/v1", "m", timeout=2)
    def test_endpoint_requires_config(self):
        with self.assertRaises(VectorError): self.store.create_collection("bad", method="endpoint")

    # GUI 冒烟：无头则跳过并诚实标注
    def test_gui_smoke(self):
        try:
            import tkinter as tk
            root = tk.Tk(); root.withdraw()
        except Exception as e:
            self.skipTest(f"无头环境无 tkinter 显示，GUI 未真机验证: {e}")
        from vectorcore.gui import build_app
        self._seed()
        app = build_app(root, self.store)
        app["coll_var"].set("notes"); app["q_var"].set("向量检索"); app["search"]()
        self.assertGreater(app["results"].size(), 0)
        root.destroy()

    # v1.1 混合检索/MMR/去重
    def test_bm25_exact_term_wins(self):
        scores = bm25_scores("ERR-4042 故障码", ["普通文档讲天气", "故障码 ERR-4042 处理办法", "另一篇"])
        self.assertEqual(max(range(3), key=lambda i: scores[i]), 1)
        self.assertEqual(bm25_scores("x", []), [])
    def test_hybrid_search_fields_and_alpha(self):
        self.store.add("notes", "向量检索与 BM25 混合检索", point_id="a")
        self.store.add("notes", "小狗在公园跑步玩耍", point_id="b")
        r = self.store.search("notes", "BM25 混合", hybrid=True, alpha=0.5)
        self.assertEqual(r[0]["id"], "a")
        for k in ("vector_score", "bm25_score", "rrf_score"): self.assertIn(k, r[0])
        with self.assertRaises(VectorError):
            self.store.search("notes", "x", hybrid=True, alpha=2)
    def test_mmr_diversifies(self):
        for i in range(3):
            self.store.add("notes", f"向量检索技术文档第{i}篇 内容高度相似", point_id=f"s{i}")
        self.store.add("notes", "向量检索在烹饪食谱中的应用完全不同", point_id="diff")
        plain = [r["id"] for r in self.store.search("notes", "向量检索", top_k=3)]
        mmr = [r["id"] for r in self.store.search("notes", "向量检索", top_k=3, mmr_lambda=0.3)]
        self.assertEqual(len(mmr), 3); self.assertIn("diff", mmr)
    def test_dedupe_report_then_apply_needs_confirm(self):
        self.store.add("notes", "完全相同的一段文本内容", point_id="d1")
        self.store.add("notes", "完全相同的一段文本内容", point_id="d2")
        self.store.add("notes", "毫不相干的另一段", point_id="d3")
        r = self.store.dedupe("notes")
        self.assertEqual(len(r["groups"]), 1); self.assertEqual(r["removed"], [])
        with self.assertRaises(VectorError): self.store.dedupe("notes", apply=True)
        r2 = self.store.dedupe("notes", apply=True, confirm=True)
        self.assertEqual(len(r2["removed"]), 1)
        self.assertEqual(self.store.stats("notes")["count"], 2)

if __name__ == "__main__":
    unittest.main()

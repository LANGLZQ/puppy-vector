import argparse, json, sys
from pathlib import Path
from .core import VectorStore, VectorError, chunk_text, parse_filter_expr, VERSION

def _meta(s):
    out = {}
    for part in [p.strip() for p in (s or "").split(",") if p.strip()]:
        if "=" not in part: raise VectorError(f"元数据需 k=v 形式: {part}")
        k, v = part.split("=", 1)
        try: v = float(v); v = int(v) if v == int(v) else v
        except ValueError: pass
        out[k.strip()] = v
    return out

def main(argv=None):
    p = argparse.ArgumentParser(prog="puppy-vector", description="小狗向量库（本地 TF-IDF/哈希向量，非神经嵌入；可对接本地 embedding 端点）")
    p.add_argument("--home", help="数据目录（默认 ~/.puppy-vector 或 PUPPY_VECTOR_HOME）")
    p.add_argument("--version", action="version", version=f"puppy-vector {VERSION}")
    sub = p.add_subparsers(dest="cmd")

    c = sub.add_parser("create", help="建集合"); c.add_argument("name")
    c.add_argument("--dim", type=int, default=256)
    c.add_argument("--method", choices=["hash", "tfidf", "endpoint"], default="tfidf")
    c.add_argument("--endpoint-url"); c.add_argument("--model"); c.add_argument("--api-key-env")

    sub.add_parser("list", help="列集合")
    d = sub.add_parser("delete", help="删集合"); d.add_argument("name")
    s = sub.add_parser("stats", help="统计"); s.add_argument("name", nargs="?")

    a = sub.add_parser("add", help="入库一条文本（--chunk 自动分块）")
    a.add_argument("collection"); a.add_argument("text")
    a.add_argument("--meta", default=""); a.add_argument("--id")
    a.add_argument("--chunk", action="store_true"); a.add_argument("--chunk-size", type=int, default=500)
    a.add_argument("--chunk-overlap", type=int, default=50)
    a.add_argument("--chunk-mode", choices=["length", "paragraph"], default="length")

    f = sub.add_parser("add-file", help="批量入库文件（默认分块）")
    f.add_argument("collection"); f.add_argument("files", nargs="+")
    f.add_argument("--no-chunk", action="store_true"); f.add_argument("--chunk-size", type=int, default=500)

    m = sub.add_parser("add-many", help="批量入库：JSONL 文件，每行 {text,metadata,id} 或纯文本行")
    m.add_argument("collection"); m.add_argument("file"); m.add_argument("--chunk", action="store_true")

    q = sub.add_parser("search", help="相似搜索")
    q.add_argument("collection"); q.add_argument("query")
    q.add_argument("-k", "--top-k", type=int, default=5)
    q.add_argument("--threshold", type=float)
    q.add_argument("--filter", default="", help="如 cat=笔记,score>=3,title~=狗")
    q.add_argument("--hybrid", action="store_true", help="BM25+向量 RRF 混合检索")
    q.add_argument("--alpha", type=float, default=0.5, help="混合中向量权重 0-1")
    q.add_argument("--mmr", type=float, default=None, help="MMR 多样性 lambda 0-1，如 0.7")
    dd = sub.add_parser("dedupe", help="找重复/近重复点（默认只报告，--apply --yes 才删）")
    dd.add_argument("collection"); dd.add_argument("--threshold", type=float, default=0.98)
    dd.add_argument("--apply", action="store_true"); dd.add_argument("--yes", action="store_true")

    pts = sub.add_parser("points", help="列出点（分页）")
    pts.add_argument("collection"); pts.add_argument("--limit", type=int, default=20)
    pts.add_argument("--offset", type=int, default=0); pts.add_argument("--filter", default="")

    dp = sub.add_parser("delete-point"); dp.add_argument("collection"); dp.add_argument("id")
    e = sub.add_parser("export", help="导出集合 JSON"); e.add_argument("collection"); e.add_argument("path")
    i = sub.add_parser("import", help="导入集合 JSON"); i.add_argument("path")
    i.add_argument("--name"); i.add_argument("--overwrite", action="store_true")
    ch = sub.add_parser("chunk", help="预览分块"); ch.add_argument("text")
    ch.add_argument("--size", type=int, default=500); ch.add_argument("--overlap", type=int, default=50)
    ch.add_argument("--mode", choices=["length", "paragraph"], default="length")

    args = p.parse_args(argv)
    if not args.cmd:
        from .gui import main as gui_main
        return gui_main(home=args.home)
    try:
        with VectorStore(args.home) as store:
            if args.cmd == "create":
                print(json.dumps(store.create_collection(args.name, args.dim, args.method,
                      args.endpoint_url, args.model, args.api_key_env), ensure_ascii=False, indent=2))
            elif args.cmd == "list":
                for c in store.list_collections():
                    print(f"{c['name']}\tmethod={c['method']}\tdim={c['dim']}\tcount={c['count']}")
            elif args.cmd == "delete":
                store.delete_collection(args.name); print(f"已删除集合 {args.name}")
            elif args.cmd == "stats":
                print(json.dumps(store.stats(args.name), ensure_ascii=False, indent=2))
            elif args.cmd == "add":
                ids = store.add(args.collection, args.text, _meta(args.meta), args.id,
                                chunk=args.chunk, chunk_size=args.chunk_size,
                                chunk_overlap=args.chunk_overlap, chunk_mode=args.chunk_mode)
                print("入库 id:", ", ".join(ids))
            elif args.cmd == "add-file":
                r = store.add_files(args.collection, args.files, chunk=not args.no_chunk,
                                    chunk_size=args.chunk_size)
                print(f"入库 {len(r['ids'])} 个点"); 
                for err in r["errors"]: print("失败:", err, file=sys.stderr)
                return 1 if r["errors"] and not r["ids"] else 0
            elif args.cmd == "add-many":
                items = []
                for line in Path(args.file).read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line: continue
                    try:
                        obj = json.loads(line); items.append(obj if isinstance(obj, dict) else {"text": str(obj)})
                    except json.JSONDecodeError:
                        items.append({"text": line})
                ids = store.add_many(args.collection, items, chunk=args.chunk)
                print(f"批量入库 {len(ids)} 个点")
            elif args.cmd == "search":
                for r in store.search(args.collection, args.query, args.top_k, args.threshold,
                                      parse_filter_expr(args.filter), hybrid=args.hybrid,
                                      alpha=args.alpha, mmr_lambda=args.mmr):
                    extra = (f" vec={r['vector_score']:.4f} bm25={r['bm25_score']:.4f}"
                             if "bm25_score" in r else "")
                    print(f"{r['score']:.6f}{extra}\t{r['id']}\t{r['metadata']}\t{r['text'][:120]}")
            elif args.cmd == "dedupe":
                r = store.dedupe(args.collection, args.threshold, args.apply, args.yes)
                print(json.dumps(r, ensure_ascii=False, indent=2))
                if r["groups"] and not args.apply:
                    print("以上为报告，未删除。确认后加 --apply --yes 删除每组重复项（保留首个）。")
            elif args.cmd == "points":
                for r in store.list_points(args.collection, args.limit, args.offset,
                                           parse_filter_expr(args.filter)):
                    print(f"{r['id']}\t{r['metadata']}\t{r['text'][:120]}")
            elif args.cmd == "delete-point":
                print("已删除" if store.delete_point(args.collection, args.id) else "未找到该点")
            elif args.cmd == "export":
                data = store.export_collection(args.collection, args.path)
                print(f"已导出 {len(data['points'])} 个点 -> {args.path}")
            elif args.cmd == "import":
                c = store.import_collection(args.path, args.name, args.overwrite)
                print(f"已导入集合 {c['name']}（{c['count']} 个点）")
            elif args.cmd == "chunk":
                for i, piece in enumerate(chunk_text(args.text, args.size, args.overlap, args.mode)):
                    print(f"--- chunk {i} ({len(piece)} 字) ---\n{piece}")
        return 0
    except VectorError as e:
        print(f"错误: {e}", file=sys.stderr); return 1

if __name__ == "__main__":
    raise SystemExit(main())

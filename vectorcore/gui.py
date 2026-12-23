"""tkinter GUI：集合选择/新建、入库、搜索、结果列表。无头环境 main() 明确报错不假装。"""
from .core import VectorStore, VectorError, parse_filter_expr

def build_app(root, store):
    import tkinter as tk
    from tkinter import ttk, messagebox
    root.title("小狗向量库 puppy-vector（本地 TF-IDF，非神经嵌入）")
    root.geometry("860x600")
    top = ttk.Frame(root, padding=8); top.pack(fill="x")
    ttk.Label(top, text="集合:").pack(side="left")
    coll_var = tk.StringVar()
    combo = ttk.Combobox(top, textvariable=coll_var, width=24); combo.pack(side="left", padx=4)
    status = tk.StringVar(value="就绪")
    def refresh():
        names = [c["name"] for c in store.list_collections()]
        combo["values"] = names
        if names and coll_var.get() not in names: coll_var.set(names[0])
        status.set("集合: " + (", ".join(f"{c['name']}({c['count']})" for c in store.list_collections()) or "无"))
    def create():
        name = coll_var.get().strip()
        if not name: messagebox.showwarning("提示", "先在集合框输入新集合名"); return
        try: store.create_collection(name); refresh()
        except VectorError as e: messagebox.showerror("错误", str(e))
    def delete():
        if not coll_var.get(): return
        if messagebox.askyesno("确认", f"删除集合 {coll_var.get()} 及其全部数据？"):
            try: store.delete_collection(coll_var.get()); coll_var.set(""); refresh()
            except VectorError as e: messagebox.showerror("错误", str(e))
    ttk.Button(top, text="新建集合", command=create).pack(side="left", padx=2)
    ttk.Button(top, text="删除集合", command=delete).pack(side="left", padx=2)
    ttk.Button(top, text="刷新", command=refresh).pack(side="left", padx=2)

    mid = ttk.Frame(root, padding=8); mid.pack(fill="x")
    ttk.Label(mid, text="入库文本:").pack(anchor="w")
    add_text = tk.Text(mid, height=4); add_text.pack(fill="x")
    row = ttk.Frame(mid); row.pack(fill="x", pady=4)
    ttk.Label(row, text="元数据 k=v,k2=v2:").pack(side="left")
    meta_var = tk.StringVar(); ttk.Entry(row, textvariable=meta_var, width=30).pack(side="left", padx=4)
    def add():
        meta = {}
        for part in [p.strip() for p in meta_var.get().split(",") if p.strip()]:
            if "=" in part: k, v = part.split("=", 1); meta[k.strip()] = v.strip()
        try:
            ids = store.add(coll_var.get(), add_text.get("1.0", "end").strip(), meta, chunk=True)
            status.set(f"入库 {len(ids)} 个点"); refresh()
        except Exception as e: messagebox.showerror("错误", str(e))
    ttk.Button(row, text="入库（自动分块）", command=add).pack(side="left")

    srow = ttk.Frame(root, padding=8); srow.pack(fill="x")
    ttk.Label(srow, text="搜索:").pack(side="left")
    q_var = tk.StringVar(); ttk.Entry(srow, textvariable=q_var, width=36).pack(side="left", padx=4)
    ttk.Label(srow, text="过滤 k=v:").pack(side="left")
    f_var = tk.StringVar(); ttk.Entry(srow, textvariable=f_var, width=20).pack(side="left", padx=4)
    results = tk.Listbox(root, height=16); results.pack(fill="both", expand=True, padx=8)
    def search():
        results.delete(0, "end")
        try:
            for r in store.search(coll_var.get(), q_var.get(), top_k=20,
                                  filter_spec=parse_filter_expr(f_var.get()),
                                  hybrid=hybrid_var.get(),
                                  mmr_lambda=0.7 if mmr_var.get() else None):
                tag = f" bm25={r['bm25_score']:.2f}" if "bm25_score" in r else ""
                results.insert("end", f"{r['score']:.4f}{tag}  {r['metadata']}  {r['text'][:100]}")
            status.set(f"命中 {results.size()} 条")
        except Exception as e: messagebox.showerror("错误", str(e))
    hybrid_var = tk.BooleanVar(); mmr_var = tk.BooleanVar()
    ttk.Checkbutton(srow, text="混合BM25", variable=hybrid_var).pack(side="left")
    ttk.Checkbutton(srow, text="MMR多样", variable=mmr_var).pack(side="left")
    ttk.Button(srow, text="搜索", command=search).pack(side="left", padx=4)
    ttk.Label(root, textvariable=status, padding=6).pack(anchor="w")
    refresh()
    return {"combo": combo, "results": results, "search": search, "refresh": refresh,
            "coll_var": coll_var, "q_var": q_var}

def main(home=None):
    try:
        import tkinter as tk
        root = tk.Tk()
    except Exception as e:
        print(f"无法打开图形界面（无显示环境？）: {e}\n请用 CLI：python puppy_vector.py --help")
        return 1
    store = VectorStore(home)
    build_app(root, store)
    root.mainloop()
    store.close()
    return 0

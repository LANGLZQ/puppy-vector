# 小狗向量库 puppy-vector v1.1.0

本地向量库：集合管理、文本分块、本地向量化、余弦相似搜索、元数据过滤、
SQLite 持久化、JSON 导入导出、批量入库、tkinter 检索 GUI。无广告、无账号、
无会员，数据全在本机，纯 Python 标准库。

> **诚实标注**：本地 `tfidf`/`hash` 是词面向量（TF-IDF + 哈希），**不是神经
> 语义嵌入**——擅长关键词/词面相关，同义词与跨语言语义理解有限。想要真语义
> 向量，用 `endpoint` 集合对接本地 OpenAI 兼容 `/embeddings` 服务
> （如 Ollama / LM Studio / vLLM），失败会明确报错，不假装成功。

## 用法
```bash
python puppy_vector.py                       # 图形界面（集合/入库/搜索/结果）
python puppy_vector.py create notes          # 建集合（默认 tfidf, dim=256）
python puppy_vector.py create sem --method endpoint \
    --endpoint-url http://localhost:11434/v1 --model nomic-embed-text
python puppy_vector.py add notes "小狗喜欢在公园跑步" --meta cat=宠物,score=5
python puppy_vector.py add notes "很长的文档……" --chunk --chunk-size 500 --chunk-mode paragraph
python puppy_vector.py add-file notes a.txt b.md        # 批量文件入库（自动分块）
python puppy_vector.py add-many notes data.jsonl        # 每行 {text,metadata,id} 或纯文本
python puppy_vector.py search notes 向量检索 -k 5 --threshold 0.1 --filter cat=技术,score>=3
python puppy_vector.py list / stats [集合] / points notes --limit 20
python puppy_vector.py export notes out.json
python puppy_vector.py import out.json --name copy
python puppy_vector.py delete notes
python puppy_vector.py chunk "长文本……" --size 300 --overlap 50
```
数据目录：`~/.puppy-vector/vector.db`（SQLite；`--home` 或环境变量
`PUPPY_VECTOR_HOME` 可改）。过滤语法：`k=v` 等值、`k~=v` 包含、
`k>=n/k<=n/k>n/k<n` 数值比较，逗号 AND；程序接口还支持
`$in/$ne/$exists/$or/$and/$not`。

## 设计（学同类优点，自写实现，详见 RESEARCH.md）
- 学 Qdrant：集合+点(id/向量/payload)模型、搜索前元数据预过滤、分数阈值、分页 scroll。
- 学 Chroma：嵌入式零服务、集合内文档+元数据一体、upsert 语义。
- 学 pgvector/FAISS：余弦为默认度量、精确扫描保证召回（小规模不用 ANN）。

## 短板（诚实）
- 本地向量非神经嵌入（见上）；无 HNSW/ANN 索引，暴力扫描适合个人级
  （万级点以内流畅，十万级以上会慢）；无分布式/多用户/权限；
  无神经重排序（cross-encoder）；混合检索已做（v1.1）；endpoint 模式需自备 embedding 服务。
  GUI 已用 Xvfb 无头冒烟验证构建与搜索，未真机视觉验证。

## v1.1 新增
```bash
python puppy_vector.py search notes ERR-4042 --hybrid            # BM25+向量 RRF 融合
python puppy_vector.py search notes 向量检索 --hybrid --alpha 0.7 --mmr 0.7
python puppy_vector.py dedupe notes                               # 只报告重复组
python puppy_vector.py dedupe notes --apply --yes                 # 确认后删重复（保留首个）
```
- 混合检索学 Qdrant/Weaviate/Milvus：精确词（编号/故障码）靠 BM25，词面相关靠向量，RRF 按名次融合免归一化。
- MMR 在相关性与多样性间权衡（lambda 越大越重相关）；相似度用存储向量，tfidf 集合为无 IDF 近似。
- GUI 搜索行新增「混合BM25」「MMR多样」勾选。
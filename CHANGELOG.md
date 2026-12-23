# CHANGELOG

## v1.1.0（2026-12-22 晚上轮）
- 混合检索：BM25 词面分 + 向量分 RRF 融合（学 Qdrant/Weaviate/Milvus/LanceDB），
  search --hybrid --alpha 向量权重，结果带 vector_score/bm25_score/rrf_score 可解释分。
  精确编号/故障码类查询不再被纯向量漏掉。
- MMR 多样性重排：search --mmr 0.7，抑制近重复结果占满 top-k。
- 去重 dedupe：报告完全/近重复组，默认只报告不删，--apply --yes 才删（保留首个）。
- GUI 新增「混合BM25」「MMR多样」勾选。测试 24→28（1 跳过：无头 GUI 项在 Xvfb 下另行冒烟通过）。
## v1.0.0（2026-12-22）
首版，真落地：
- 集合管理：建/删/列/统计（点数、维度、方法、元数据键、平均文本长、DB 大小）。
- 文本分块：按长度+重叠（句界优先断开）、按段落打包，长段落自动回退长度分块。
- 本地向量化：TF-IDF（搜索时按当前语料 IDF 重算）/哈希向量，中文单字+bigram，
  诚实标注非神经嵌入；endpoint 模式对接 OpenAI 兼容 /embeddings，失败明确报错。
- 余弦相似搜索：top-k、分数阈值、元数据预过滤（等值/包含/范围/$in/$exists/$or/$and/$not）。
- 持久化：SQLite 单文件，数据目录可配置（--home / PUPPY_VECTOR_HOME），重开可查。
- 导入导出：集合 JSON（puppy-vector/1 格式，含向量），可改名/覆盖导入。
- 批量入库：add-many（JSONL/纯文本行）、add-file（多文件自动分块、单文件失败不拖垮整批）。
- CLI 全子命令 + tkinter GUI（集合选择/新建/删除、入库、过滤搜索、结果列表）。
- 24 个单元测试全过（含 Xvfb 下 GUI 冒烟；无显示环境该项自动跳过）。

已知短板：无 ANN 索引（暴力精确扫描，个人万级规模定位）、本地向量非语义嵌入、
无混合检索/重排序/分布式，GUI 未真机视觉验证。

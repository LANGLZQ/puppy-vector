# 调研 RESEARCH（2026-12-22，网络+GitHub 向搜索）

搜了谁：Qdrant（重点）、Milvus、Weaviate、Chroma、pgvector、FAISS，
兼及 Pinecone、LanceDB 的对比资料。只学公开的产品优点/概念，自写实现，
未复制任何开源代码（各家许可证：Qdrant/Chroma/Milvus Apache-2.0、
Weaviate BSD-3、pgvector PostgreSQL、FAISS MIT——本项目未引入其代码）。

| 对象 | 抽到的优点 | 落地到本项目 | 没做/为什么 |
|---|---|---|---|
| Qdrant | 集合+点(id/向量/payload JSON)两层模型；payload 过滤与向量搜索一体、预过滤；score threshold；scroll 分页；upsert；集合定维度/度量 | 集合+点模型、元数据预过滤（等值/包含/范围/$in/$or/$not）、阈值、points 分页、upsert、集合 dim/method | filterable HNSW、量化、分布式分片、命名/稀疏向量——个人单机用不上且纯标准库做不动 |
| Chroma | 嵌入式 Python 库、零服务起步；集合内文档+元数据+id 一体；where/where_document 过滤；默认内置 embedding 函数 | 零服务嵌入式、文档+元数据一体入库、--filter 过滤、内置本地向量化开箱即用 | 内置神经 embedding（需下载模型/依赖，违背纯标准库；改为诚实 TF-IDF + 可对接本地端点） |
| Milvus | 索引类型全（IVF/HNSW/DiskANN/GPU）、布尔表达式过滤、亿级分布式 | 布尔组合过滤（$and/$or/$not） | 分布式/GPU/多索引——规模定位不同 |
| Weaviate | 混合检索 BM25+向量、自动向量化模块、多租户 | 「自动向量化」思路→入库即自动分块+向量化 | BM25 混合融合、多租户——v1 不做，列入短板 |
| pgvector | 与现有数据同库、SQL WHERE 过滤、事务 | SQLite 单文件持久化、元数据与向量同库 | SQL 接口/事务级并发——单机单写足够 |
| FAISS | 精确 Flat 检索召回 100%、纯库无元数据需自建周边 | 精确余弦扫描（小规模召回最优）+ 自建元数据/持久化周边 | ANN 索引（IVF/PQ/HNSW）——万级以内精确扫描够用，诚实标注规模上限 |
| Pinecone/LanceDB（对比资料） | 命名空间隔离、嵌入式列式存储 | 集合隔离 | 云托管/列式格式——与本地定位不符 |

## 本地向量化的诚实取舍
无神经模型时，TF-IDF+哈希是可解释、零依赖的词面相关度；中文用单字+bigram。
真语义靠 endpoint 模式对接用户本地 OpenAI 兼容 /embeddings 服务，
维度以端点返回为准并校验一致性，失败明确报错。

## v1.1.0 晚上轮调研（2026-12-22，网络+GitHub，只学思路不抄代码）
| 对象 | 抽的优点 | 落地 |
|---|---|---|
| Qdrant（Apache-2.0） | dense+sparse 混合、RRF/DBSF 融合、BM25 全文索引 | BM25+向量 RRF 融合、alpha 权重、融合分可解释 |
| Weaviate（BSD-3） | BM25F+向量 hybrid、alpha 旋钮 | --alpha 向量权重（语义同向） |
| Milvus（Apache-2.0） | 内置 BM25、RRF/加权 ranker、重排管线 | RRF 融合；模型重排不做（无本地模型） |
| LanceDB（Apache-2.0） | 嵌入式混合检索、RRF 默认融合器 | 同为嵌入式定位，RRF 默认思路 |
| Chroma（Apache-2.0） | 嵌入式简单；开源版混合检索弱（云端才有） | 本地直接给混合检索，不设付费墙 |
| pgvector/FAISS/Meilisearch/Infinity（对照） | 精确扫描召回、混合+重排成标配、MMR 多样性 | 保留精确扫描，补 MMR 多样性重排与去重 |
没做：HNSW/ANN、量化、cross-encoder 重排、分布式——个人规模精确扫描+RRF 已够，诚实列短板。
BM25/RRF/MMR 均为公开标准算法，公式自写实现，未复制任何项目代码。
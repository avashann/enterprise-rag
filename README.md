# Enterprise Knowledge Assistant (RAG-based)
> 基于 RAG 架构的企业内部知识问答系统

基于 RAG 架构的企业内部知识管理问答系统，支持 HR 政策查询、IT 规范解读、内部流程检索等场景。

## Overview

该项目实现了一条完整的 RAG 问答链路，包括文档解析、分块、向量化、混合检索、重排序与答案生成。  
系统能够基于企业内部 PDF 文档回答问题，并输出带来源的可追溯回答，以降低幻觉风险、提升知识获取效率。

## Architecture

![RAG Architecture](assets/rag_architecture_diagram.svg)

## Features

- 支持企业内部 PDF 文档问答
- 支持来源文档、章节、页码展示
- Hybrid Search：Dense + BM25 双路召回
- Cohere Reranker 精排
- Streamlit 聊天式交互界面
- 面向企业知识助手场景的最小可运行 Demo

## 系统架构
```
PDF文档 → PyMuPDF解析 → Hierarchical Chunking
→ BGE Embedding → Qdrant向量存储
→ Hybrid Search（Dense + BM25 RRF融合）
→ Cohere Reranker → DeepSeek生成回答
```

## 技术栈

- **文档解析**：PyMuPDF4LLM（Markdown结构保留）
- **Embedding**：BAAI/bge-small-zh-v1.5（本地推理，数据不出本机）
- **向量数据库**：Qdrant
- **检索策略**：Dense + BM25 双路 RRF 融合
- **精排**：Cohere Rerank multilingual-v3.0
- **生成模型**：DeepSeek Chat
- **前端**：Streamlit

## Demo

![Flow](assets/demo.png)


## 快速启动

**1. 启动Qdrant**
```bash
docker run -p 6333:6333 qdrant/qdrant
```

**2. 安装依赖**
```bash
conda create -n rag-project python=3.11 -y
conda activate rag-project
pip install -r requirements.txt
```

**3. 配置环境变量**
```bash
cp .env.example .env
# 编辑 .env 填入你的 API Key
```

**4. 放入PDF文档**
```bash
# 把你的企业文档放入 data/ 文件夹
```

**5. 文档入库**
```bash
python src/ingestion.py
```

**6. 启动应用**
```bash
streamlit run app.py
```

## 核心设计决策

**Hierarchical Chunking**：Child chunk（~900字符）做检索保证精准，命中后返回Parent全文给LLM保证上下文完整。

**Hybrid Search**：Dense语义检索解决语义相似召回，BM25关键词检索解决专有术语召回失效问题，RRF融合取长补短。

**幻觉控制**：Prompt层强制约束模型只基于检索内容回答，每条回答标注来源文档和章节。
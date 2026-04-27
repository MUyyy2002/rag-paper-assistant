# 通信/信号论文问答RAG系统

## 目标

构建一个面向通信/信号论文的RAG问答系统，支持PDF解析、向量检索、问答、引用溯源和Web/API访问。

## v1功能

- PDF文本解析与切分
- BM25检索与本地向量检索
- 基于检索片段的问答
- 答案引用原文页码或段落
- FastAPI接口
- Swagger接口文档

## 技术栈

- Python
- PyMuPDF
- FastAPI
- BM25
- 本地 Hashing Embedding
- pytest

## 里程碑

- [x] M1：能解析PDF并建立索引
- [x] M2：能问答并返回引用
- [x] M3：提供API和演示文档
- [x] M4：整理技术博客和简历描述

项目复盘：[通信/信号论文问答 RAG 系统 v1 复盘](../../02-notes/rag-paper-assistant-v1-review.md)

## Demo 验收记录

本地服务启动后访问：

- `GET http://127.0.0.1:8000/health`
- `POST http://127.0.0.1:8000/ask`
- Swagger UI：`http://127.0.0.1:8000/docs`

演示请求：

```json
{
  "question": "这篇论文解决了什么问题？",
  "top_k": 5,
  "evidence": 3,
  "retrieval_mode": "auto"
}
```

演示结果应包含：

- `answer`：基于论文证据生成的简短回答
- `citations`：返回 `chunk_id`、`page_number` 和 `score`
- `evidence`：返回可追溯的原文片段
- `retrieval_mode`：当前索引存在时应返回 `vector`

当前本地验收结果：Swagger UI 能正常返回中文回答、页码引用和原文证据；`retrieval_mode=auto` 时实际命中 `vector`。

## 简历表达草稿

设计并实现面向通信/信号论文的RAG问答系统，完成PDF解析、向量检索、引用溯源与FastAPI服务化，提升领域文献检索和论文阅读效率。

## 我的v1定义

用户：我自己，电子信息研究生

场景：阅读通信/信号/AI论文时，快速问论文内容并定位出处。

核心问题：论文篇幅较长，阅读时很难快速定位某个概念、方法、实验结果或公式解释，希望通过问答方式辅助理解，同时保留原文引用，避免回答没有依据。

## v1最小功能

- 输入：1篇PDF论文
- 文本处理：提取PDF文本，并按段落或固定长度切分
- 检索：根据用户问题，从论文片段中找到最相关的内容
- 回答：基于检索片段生成简短回答
- 引用：回答中给出来源页码、段落或片段编号
- 形式：先做命令行或FastAPI接口，不做复杂前端

## v1不做什么

- 不支持批量论文库
- 不做用户登录
- 不做复杂网页界面
- 不追求多轮Agent工作流
- 不做自动论文综述生成

## 第一个验收标准

拿一篇通信/信号/AI相关PDF论文，系统能够回答：

1. 这篇论文解决了什么问题？
2. 它用了什么核心方法？
3. 实验指标相比baseline有什么提升？
4. 这个方法有什么局限？
5. 原文中哪里支持这个回答？

## v1技术方案草稿

### 数据流

PDF论文 -> 文本提取 -> 文本切分 -> 向量化 -> 向量检索 -> LLM生成回答 -> 返回答案和引用来源

### 初始技术选择

- PDF解析：PyMuPDF
- 文本切分：按段落或固定长度切分
- 向量模型：先用本地或轻量embedding模型，后续再替换
- 向量库：FAISS 或 Chroma，v1先选一个简单的
- 接口：FastAPI
- 前端：v1不做复杂前端，先用API或命令行

### v1接口

- `GET /health`：检查服务是否启动
- `POST /ask`：输入问题，返回答案和引用片段
## 第 1 步：PDF文本提取

目标：先完成最小闭环，输入 1 篇 PDF，输出前几页文本和页码。

### 本地准备

```powershell
cd "D:\ResearchWorkspace\03-projects\rag-paper-assistant"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

### 运行示例

```powershell
.\.venv\Scripts\python.exe scripts\extract_pdf_text.py "D:\path\to\paper.pdf" --pages 3
```

验收标准：终端能看到 `Page 1`、`Page 2`、`Page 3` 以及对应论文文本。若页面输出为空，说明 PDF 可能是扫描版，后续需要 OCR。
## 第 2 步：文本切分为可检索片段

目标：把 PDF 每页文本切成带页码的 JSONL 片段，为后续向量检索和引用溯源做准备。

```powershell
cd "D:\ResearchWorkspace\03-projects\rag-paper-assistant"
.\.venv\Scripts\python.exe scripts\build_chunks.py "data\papers\rag-survey-2312.10997.pdf"
```

默认输出：`data\processed\chunks.jsonl`。每行包含 `chunk_id`、`page_number`、`text`。
## 第 3 步：最简关键词/BM25检索

目标：先不用向量模型，直接从 `chunks.jsonl` 找到能支撑回答的原文片段。

```powershell
cd "D:\ResearchWorkspace\03-projects\rag-paper-assistant"
.\.venv\Scripts\python.exe scripts\search_chunks.py "这篇论文解决了什么问题？" --top-k 3
```

验收标准：输出结果里能看到相关 `chunk_id`、`page` 和原文证据。此阶段只做证据检索，不生成最终自然语言答案。
## 第 4 步：基于证据生成离线回答

目标：先不用大模型，基于 BM25 检索片段生成保守回答，并同时输出页码和原文证据。

```powershell
cd "D:\ResearchWorkspace\03-projects\rag-paper-assistant"
.\.venv\Scripts\python.exe scripts\answer_question.py "这篇论文解决了什么问题？"
.\.venv\Scripts\python.exe scripts\answer_question.py "它用了什么核心方法？"
.\.venv\Scripts\python.exe scripts\answer_question.py "实验指标相比baseline有什么提升？"
.\.venv\Scripts\python.exe scripts\answer_question.py "这个方法有什么局限？"
```

验收标准：每次输出都包含 `简短回答`、`引用页码` 和 `原文证据`。当前版本是离线规则回答器，后续再替换为 LLM 生成层。
## 第 5 步：FastAPI接口

目标：把命令行问答包装成 HTTP 接口，提供健康检查和论文问答能力。

```powershell
cd "D:\ResearchWorkspace\03-projects\rag-paper-assistant"
.\.venv\Scripts\python.exe scripts\serve_api.py
```

启动后访问：

- `GET http://127.0.0.1:8000/health`
- `POST http://127.0.0.1:8000/ask`

`POST /ask` 请求示例：

```json
{
  "question": "这篇论文解决了什么问题？",
  "top_k": 5,
  "evidence": 3
}
```

验收标准：`/health` 返回 `status=ok` 和 chunk 数量；`/ask` 返回 `answer`、`citations` 和 `evidence`。
## 第 6 步：可选 LLM 生成回答

目标：保留本地检索、引用页码和原文证据，只把最终回答交给 OpenAI 模型生成。

默认仍然使用离线规则回答，不会产生 API 调用。要启用 LLM：

```powershell
$env:OPENAI_API_KEY="你的API Key"
$env:OPENAI_MODEL="gpt-5.4-mini"
.\.venv\Scripts\python.exe scripts\answer_question.py "这篇论文解决了什么问题？" --use-llm
```

API 请求示例：

```json
{
  "question": "这篇论文解决了什么问题？",
  "top_k": 5,
  "evidence": 3,
  "use_llm": true,
  "model": "gpt-5.4-mini"
}
```

如果没有设置 `OPENAI_API_KEY`，系统会自动回退到离线回答，并在响应里返回 `answer_source=offline_fallback` 和 `fallback_reason`。
## 第 7 步：自动化验证

目标：用固定测试守住当前 v1 闭环，避免后续接向量检索或 LLM 时破坏已有能力。

```powershell
cd "D:\ResearchWorkspace\03-projects\rag-paper-assistant"
.\.venv\Scripts\python.exe -m pytest
```

当前测试覆盖：

- `chunks.jsonl` 可读取，且包含 RAG Survey 文本
- BM25 能检索到“论文解决什么问题”的原文证据
- 离线回答保留 citation/page/evidence
- 未设置 `OPENAI_API_KEY` 时，LLM 模式自动回退
- FastAPI `/health` 和 `/ask` 返回结构稳定

## 第 8 步：本地向量检索

目标：在不依赖外部模型服务的前提下，先用本地 Hashing Embedding 建立向量索引，验证“向量检索 + BM25 fallback”的工程结构。

```powershell
cd "D:\ResearchWorkspace\03-projects\rag-paper-assistant"
.\.venv\Scripts\python.exe scripts\build_vector_index.py
.\.venv\Scripts\python.exe scripts\search_vector.py "这篇论文解决了什么问题？" --top-k 3
.\.venv\Scripts\python.exe scripts\answer_question.py "这篇论文解决了什么问题？" --retrieval-mode auto
```

检索模式：

- `auto`：优先使用 `data\processed\vector_index.json`，缺失或无结果时回退 BM25
- `vector`：优先使用向量索引，缺失或无结果时返回 `bm25_fallback`
- `bm25`：只使用 BM25

API 中可传入：

```json
{
  "question": "这篇论文解决了什么问题？",
  "top_k": 5,
  "evidence": 3,
  "retrieval_mode": "auto"
}
```

说明：当前向量是本地 hashing 向量，适合搭建工程闭环；后续可以替换为真实 embedding 模型或向量库，但保持 `/ask` 的 `citations`、`evidence` 和 `retrieval_mode` 响应结构不变。

# 课程 PDF RAG 知识库实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建单用户本地 Streamlit 课程 PDF RAG 应用，使用木子-Ai gem-3.8-flash 回答、本地 BAAI/bge-m3 向量化，并按课程隔离本地资料。

**Architecture:** `CourseRAGEngine` 管理本地 JSON 元数据、课程 PDF 目录、Chroma collection 、本地模型及木子-Ai API 调用；Streamlit 页面只处理交互和展示。课程与文档使用 UUID 标识，检索显式限定当前课程，文件和向量数据始终写入项目本地目录。

**Tech Stack:** Python 3.10+、Streamlit、pdfplumber、ChromaDB、Google Gen AI Python SDK、Sentence Transformers、python-dotenv。

**Spec:** `docs/superpowers/specs/2026-10-09-course-rag-design.md`

## Global Constraints

- 木子-Ai gem-3.8-flash 用于生成回答。
- 本地 Sentence Transformers BAAI/bge-m3 用于生成文本向量。
- 原始 PDF、Chroma 向量库和课程元数据保存在本机。
- 向量化在本机执行，聊天请求会将相关讲义片段发送到木子-Ai。
- 删除课程时，同时删除课程 PDF 和向量数据。
- PDF 仅支持可提取文本的文件；扫描件 OCR 不在本期范围。
- 分块大小默认 1024 字符、重叠 200 字符；新参数只作用于之后上传的文档。
- 分块大小上限 1500 字符，控制单段处理长度。
- API Key 通过本地 `.env` 配置，不写入代码或版本控制。
- 空上下文使用设计稿中规定的固定中英文拒答语。

## Review Focus

- 中文长页和无空格文本的边界切块：确认相邻块按 overlap 字符重叠，且每块页码仍正确。
- 空白页或扫描型 PDF：确认不创建空文档/向量记录，并展示可理解提示。
- 同一课程同名 PDF：确认生成不同内部文档 ID，不覆盖文件或误删另一文档。
- 课程切换与删除：确认检索始终限制在选中课程，删除后课程 PDF 与 collection 均消失。
- 木子-Ai API Key 缺失或网络/API 错误：确认界面给出友好错误，日志和界面不输出密钥。
- 超长可配置分块：确认超过 1500 字符的值被界面/引擎拒绝，控制本地向量化片段长度。

---

### Task 1: 配置与本地课程/文档元数据

**Files:**
- Create: `config.py`
- Create: `rag_engine.py`
- Modify: `.gitignore`
- Modify: `requirements.txt`

**Interfaces:**
- Produces: `CourseRAGEngine(data_dir: Path, upload_dir: Path, vector_dir: Path, api_key: str | None = None)`。
- Produces: `create_kb(name: str) -> dict`, `list_all_kb() -> list[dict]`, `delete_kb(kb_id: str) -> None`。
- Produces: `list_documents(kb_id: str) -> list[dict]`, `delete_document(kb_id: str, doc_id: str) -> None`。
- `config.py` 提供模型默认值、存储目录、分块默认值与固定拒答语常量，并从环境读取 `GEMINI_API_KEY`、`GEMINI_BASE_URL`、`GEMINI_MODEL`、`LOCAL_EMBEDDING_MODEL`。

- [x] **Step 1: 建立依赖与忽略规则**

在 `requirements.txt` 声明 Streamlit、pdfplumber、chromadb、google-genai、python-dotenv；`.gitignore` 忽略 `.env`、`data/`、`uploads/`、`vector_db/`、虚拟环境和缓存，并保留 `.env.example` 可提交。

- [x] **Step 2: 实现原子化元数据存储与课程 CRUD**

在 `rag_engine.py` 使用 JSON 元数据文件记录 UUID 课程 ID、名称、创建时间和文档清单。写入采用同目录临时文件后替换；课程名不得为空白。

- [x] **Step 3: 实现课程隔离目录及删除操作**

每门课程使用 UUID 作为目录与 Chroma collection 标识。删除课程时清理其 collection、PDF 目录和元数据；部分删除失败时保留可重试信息并抛出可展示的异常。

- [x] **Step 4: 实现文档列表和单文档删除**

文档记录包含 UUID、原始文件名、页数、入库时间和入库分块参数。删除时按 `doc_id` 删除向量并清理其 PDF；同名文件可以共存。

- [ ] **Step 5: 手动核对 CRUD 与失败状态**

在隔离的临时数据目录中创建两个课程和同名文档，确认 ID 独立、列表正确；删除其中一个课程后确认其他课程保留，并模拟/检查 collection 删除异常不会静默清空元数据。

### Task 2: PDF 提取、分块与向量入库

**Files:**
- Modify: `rag_engine.py`

**Interfaces:**
- Consumes: Task 1 的 `CourseRAGEngine` 与本地目录约定。
- Produces: `upload_and_ingest_pdf(kb_id: str, file_name: str, file_bytes: bytes, chunk_size: int = 1024, overlap: int = 200) -> dict`。
- Produces: `split_page_text(text: str, chunk_size: int, overlap: int) -> list[str]`，按字符数切分并验证 `0 <= overlap < chunk_size`。

- [x] **Step 1: 实现逐页 PDF 文本提取**

使用 pdfplumber 读取上传字节流，保留从 1 开始的页码；非法 PDF、空 PDF 和全空文本 PDF 返回明确异常，不创建文档记录。

- [x] **Step 2: 实现确定性的字符分块**

对每页文本做空白清理后独立分块，不跨页合并；相邻块按 overlap 字符重复。将 Review Focus 中的中文连续文本和边界情况写入手动检查步骤。

- [x] **Step 3: 接入本地 Sentence Transformers 向量模型和 Chroma**

使用 Sentence Transformers 在本机加载 `BAAI/bge-m3`，按批次将文本编码为独立向量；metadata 保存 `kb_id`、`doc_id`、`file_name`、`page_number`。文档入库成功后再写入元数据清单。

- [x] **Step 4: 以临时文件安全保存 PDF**

保存至 `uploads/<kb_id>/<doc_id>.pdf`，使用临时文件后替换；确保 embedding 或持久化失败时清理未完成文件和向量，且允许用户重试。

- [ ] **Step 5: 手动核对入库流程**

用可复制的多页文本 PDF 核对页码 metadata、分块重叠、Chroma 持久化和同名上传；再用空白/扫描型 PDF 检查友好错误和无残留记录。

### Task 3: 当前课程检索与 Gemini 回答

**Files:**
- Create: `prompt_template.py`
- Modify: `rag_engine.py`

**Interfaces:**
- Consumes: Task 2 保存的块和 metadata；查询和文档必须使用同一个本地 embedding 模型。
- Produces: `retrieve_context(kb_id: str, query: str, top_k: int = 4) -> list[dict]`，每个结果含 `text`、`file_name`、`page_number`。
- Produces: `answer_question(kb_id: str, query: str, top_k: int = 4) -> dict`，返回 `answer: str` 与 `sources: list[dict]`。
- Prompt 只允许使用 `Reference Context`，按提问语言回答并附来源；无上下文直接返回固定拒答语。

- [x] **Step 1: 实现当前 collection 的 top-k 检索**

只打开当前 `kb_id` 对应 collection；将查询向量化并返回最多 top-k 个文本片段及引用 metadata。空 query 和无 collection 使用明确错误/空结果。

- [x] **Step 2: 编写固定提示模板和拒答逻辑**

在 `prompt_template.py` 保存系统规则与上下文模板。检索结果为空时不调用生成 API，返回固定中英拒答句。

- [x] **Step 3: 调用 木子-Ai gem-3.8-flash 生成受上下文约束的回答**

使用 `google-genai` SDK 连接木子-Ai 兼容接口，默认模型 `gem-3.8-flash`。返回答案和去重来源；捕获 API 错误为不含密钥或讲义全文的安全异常信息。

- [x] **Step 4: 手动核对引用与课程隔离**

为两个课程分别放入内容明显不同的样本文档，检查切换课程后不会返回另一课程片段；检查回答列出正确文件名和页码，无结果时返回固定拒答语。

### Task 4: Streamlit 用户界面

**Files:**
- Create: `app.py`
- Modify: `config.py`

**Interfaces:**
- Consumes: Task 1–3 的 `CourseRAGEngine` 方法。
- Session state keys: `current_kb_id`、`messages`、`chunk_size`、`overlap`、`top_k`。

- [x] **Step 1: 实现启动配置和密钥提示**

从 `.env` 加载木子-Ai `GEMINI_API_KEY`。缺少 key 时仍允许本地向量化与文档管理，但禁用聊天提问；绝不将 key 放入页面状态或日志。

- [x] **Step 2: 实现课程管理侧栏**

展示、创建、切换、删除课程；切换课程清空或切换对应聊天历史。删除需要二次确认，并同步清理 PDF 与向量。

- [x] **Step 3: 实现 PDF 上传与文档管理界面**

提供 PDF 上传、处理状态、当前课程文档清单和单文档删除；展示解析失败、空文本和 API 错误。

- [x] **Step 4: 实现参数面板和聊天引用展示**

提供 chunk size 默认 1024、overlap 默认 200、top-k 默认 4；校验 overlap 小于 chunk size。聊天记录只存当前会话，并在回答下展示来源文件和页码。

- [ ] **Step 5: 手动核对主要 UI 流程**

按创建课程、切换、上传、提问、切换课程、删除文档、删除课程的顺序操作；确认状态与磁盘内容一致，错误不会让页面崩溃。

### Task 5: 示例配置、README 与交付核对

**Files:**
- Create: `.env.example`
- Modify: `README.md`
- Modify: `COPILOT_PROMPT.md`

**Interfaces:**
- Consumes: 最终应用配置和启动命令。
- Produces: 用户可照步骤在 Windows 本机配置并启动应用。

- [x] **Step 1: 创建不含真实密钥的 `.env.example`**

列出 `GEMINI_API_KEY`、`GEMINI_BASE_URL=https://api.lk888.ai`、`GEMINI_MODEL=gem-3.8-flash`、`LOCAL_EMBEDDING_MODEL=BAAI/bge-m3`。

- [x] **Step 2: 更新项目说明文档**

在 README 中说明 Python 环境、安装依赖、复制 `.env.example` 为 `.env` 并自行填入 key、启动命令、数据本地保存位置、本地 embedding 与木子-Ai 聊天数据传输边界、参数生效行为和不支持 OCR；同步更新 COPILOT_PROMPT.md 中的 provider、依赖与本地数据约定，避免保留 OpenAI/旧 LangChain 方案。

- [x] **Step 3: 做交付前静态核对**

检查 README 命令与依赖一致；检查 `.env`、PDF、Chroma 与元数据目录在 ignore 规则中；检查仓库文件无真实 key。用户未要求执行测试，本计划不新增或运行自动化测试。


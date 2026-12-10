# 课程讲义知识库

[简体中文](README.md) | [English](README.en.md)

一个供单人本机使用的 Streamlit RAG 应用：按课程隔离 PDF 讲义，提问时从当前课程检索相关片段，并展示来源文件和页码。

## ⚠️ 安装前请先确认：首次使用要下载约 4.3 GB 的模型

本应用用**本地**模型 `BAAI/bge-m3` 把讲义文本转成向量。模型权重约 **4.3 GB**，第一次上传 PDF 时从 Hugging Face 下载，缓存在 `model_cache/`。

加上 Python 虚拟环境（约 1.6 GB）和你自己的 PDF，**建议至少预留 7 GB 可用磁盘**，并且首次上传时网络能访问 Hugging Face。

- 这是一次性开销：模型下载完成后，后续上传和提问都不再需要联网取模型。
- 这也是**必需依赖**：本应用固定使用 `BAAI/bge-m3`，不提供更小的替代模型，也没有精简版或离线包。
- **如果你不能接受这个下载量和磁盘占用，请不要安装下去**——应用会一直等这个模型，没有它连 PDF 都无法入库。

## 功能

- 创建、切换和删除课程知识库。
- 上传、列出和删除文本型 PDF；同一课程允许同名文件。
- 使用 `pdfplumber` 按页提取文本；默认按 1024 字符切块、重叠 200 字符。
- 使用本地多语言向量模型 `BAAI/bge-m3` 生成向量，并持久化到本地 Chroma。
- 使用木子-Ai 的 `gem-3.8-flash` 根据检索内容回答并显示来源页码；严格讲义模式在无检索片段时固定拒答。
- 可调分块大小（128–1500 字符）、分块重叠与检索 top-k。新参数仅用于之后上传的文件。
- 每门课程可创建多个独立问答页；聊天记录保存在本机 SQLite，切换页面、刷新或重启后仍可继续查看。
- 每道问题可单独选择是否允许模型用已有知识补充。默认关闭；开启时回答分开标注“课程文档依据”和“模型已有知识补充”。
- 问答页、单组问答、PDF 和课程的删除操作都会先显示确认提示；删除 PDF 会保留聊天记录，删除课程会一并删除该课程的问答数据。
- 仅成功回答的问题会出现在当前问答页的快捷导航中；拒答、错误和中断记录仍保存在历史中。

## 环境要求

- Python 3.10 或更新版本
- **7 GB 以上可用磁盘**：虚拟环境约 1.6 GB、向量模型约 4.3 GB，再加你要上传的 PDF
- 木子-Ai API Key 和网络连接（若要给朋友试用，则改用网关地址与试用 token，见「给朋友试用」）
- 首次使用能访问 Hugging Face：`BAAI/bge-m3` 的 4.3 GB 权重需要从这里下载

### Windows 安装

在项目根目录打开 PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

在打开的 `.env` 中填入你自己的木子-Ai API Key：

```env
GEMINI_API_KEY=在这里填写你的密钥
GEMINI_BASE_URL=https://api.lk888.ai
GEMINI_MODEL=gem-3.8-flash
LOCAL_EMBEDDING_MODEL=BAAI/bge-m3
```

保存后启动应用：

```powershell
streamlit run app.py
```

如果 PowerShell 提示找不到 `streamlit` 命令，通常是虚拟环境没有激活。先确认命令行提示符前出现 `(.venv)`；如果没有，运行：

```powershell
.\.venv\Scripts\Activate.ps1
```

也可以不激活虚拟环境，直接使用项目虚拟环境启动：

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

如果仍提示找不到 Streamlit，请在项目根目录安装依赖：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

浏览器打开 Streamlit 显示的本机地址，通常为 <http://localhost:8501>。修改 `.env` 后需要重启 Streamlit。

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
# 编辑 .env 并填写木子-Ai 的 GEMINI_API_KEY
streamlit run app.py
```

## 数据保存与密钥

- `uploads/`：按课程 ID 保存原始 PDF。
- `vector_db/`：本地 Chroma 向量数据。
- `data/knowledge_bases.json`：课程和文档索引信息。
- `data/chat_history.sqlite3`：问答页、问答记录、回答模式和来源信息。
- `model_cache/`：首次使用时下载并缓存的本地向量模型（`BAAI/bge-m3`，约 4.3 GB）。
- `.env`：本机木子-Ai API Key、服务地址和模型设置。

这些目录和 `.env` 均由 `.gitignore` 排除，不要把密钥贴到聊天中或提交到 GitHub。PDF、向量和向量模型文件保存在本机；上传 PDF 时由本地模型生成向量。提问时，检索出的讲义片段和问题会发送到 `api.lk888.ai` 生成回答。若在其他电脑运行该程序，使用者需要在那台电脑单独配置 API Key 并下载本地模型。

## 给朋友试用（不暴露密钥）

把真正的 API Key 留在自己的服务器上，朋友只拿到一个可随时撤销的试用 token：

1. 按 [worker/README.md](worker/README.md) 部署 Cloudflare Worker，写入 `LK888_KEY` 和 `TRIAL_TOKENS` 两个 secret。
2. 把仓库地址、Worker 地址和试用 token 发给朋友（一人一个 token）。
3. 朋友按 [TRIAL.md](TRIAL.md) 安装，用 `.env.trial.example` 生成 `.env`。

应用代码不需要任何改动：`GEMINI_BASE_URL` 指向 Worker，`GEMINI_API_KEY` 填试用 token，真 key 只在 Cloudflare 上，撤销某个人只需从 `TRIAL_TOKENS` 里删掉他那一条。

## 使用流程

1. 在侧边栏创建课程知识库并选择当前课程。
2. 上传文本型 PDF，等待提取、分块和向量入库完成。
3. 在侧边栏创建一个或多个问答页；每页的聊天历史彼此独立并持续保存在本机。
4. 输入问题前，可选择是否允许模型用自身已有知识补充本题。该选择只用于当前提交的问题，并随回答记录保存。
5. 查看回答中的课程 PDF 文件名和页码；开启知识补充后，课程证据与模型已有知识会分开显示。侧栏快捷导航只列出成功回答的问题。
6. 删除单个问答、问答页、PDF 或课程时，确认弹窗会说明删除范围。

## 当前限制

- 不支持扫描件 OCR；没有可提取文字的 PDF 会显示提示。
- 图片中的数学公式和其他图像内容不会被识别。
- 弱相关检索结果可能导致答案不准确；严格讲义模式只在没有检索结果时固定拒答，开启模型知识补充后仍可能依据模型已有知识回答。
- 修改分块设置不会自动重建已有文档的向量。要应用新设置，需要删除并重新上传相应 PDF。
- 问答记录不自动过期或清理；只有用户明确删除问答、问答页或课程时才会删除相应记录。
- 模型已有知识来自模型训练和生成能力，不是额外检索的数据库，也不等同于联网搜索。当前版本没有联网搜索功能；项目只预留了通用搜索接口。
- 本地向量模型 `BAAI/bge-m3` 的权重约 4.3 GB，首次使用必须从 Hugging Face 下载，之后使用本机缓存。应用固定使用该模型：不支持换成更小的模型，也没有精简版；改用它会让已有向量失去可比性，必须重建全部文档。
- 向量生成在本地运行，不产生向量 API 用量；聊天回答仍调用木子-Ai API，可能产生用量或费用。
- 这是本地单用户应用，不提供登录或访问控制；不要将其暴露给不可信网络。

## 运行测试

测试使用标准库 `unittest`，不需要额外安装依赖：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -t . -v
```

覆盖分块边界、问答页与问答记录的 SQLite 存储、以及两种回答模式的提示词规则；不覆盖需要联网的模型下载和木子-Ai 调用。

## 项目文件

```text
app.py                  Streamlit 用户界面
config.py               环境变量、模型和目录配置
rag_engine.py           PDF 解析、本地向量化、Chroma 检索与木子-Ai 调用
prompt_template.py      讲义问答提示规则
chat_store.py           本机 SQLite 问答页和聊天记录存储
search_provider.py      未来联网搜索的通用接口（当前不执行搜索）
requirements.txt        Python 依赖
tests/                  单元测试（标准库 unittest）
worker/                 试用网关（Cloudflare Worker，隐藏真实密钥）
TRIAL.md                给试用者的安装与反馈说明
.env.trial.example      试用配置模板，不含真实 token
.env.example            本地配置示例，不含真实密钥
data/                   本地课程元数据
  chat_history.sqlite3  本地问答页和聊天记录
uploads/                本地课程 PDF
vector_db/              本地 Chroma 数据
model_cache/            本地向量模型缓存
```

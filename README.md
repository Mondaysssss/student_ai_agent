# Personal Course RAG Knowledge Base
> 个人课程RAG知识库｜上传课程PDF讲义，基于文档内容问答，支持多课程知识库隔离，用于学生课程复习。
> Built with Python + Streamlit + LlamaIndex/LangChain + Chroma Vector DB

## Project Overview
### Background
During postgraduate study, course materials (lecture notes, tutorial slides, past papers) are stored as scattered PDF files. General LLMs often give answers inconsistent with the professor’s definition in lecture notes.
This RAG system lets users upload text-based PDF documents, build separated knowledge bases for different courses, ask natural language questions, and get answers strictly grounded on uploaded PDFs with page citation.

### Core Features
- Create & switch independent knowledge base for each course (isolate documents between courses)
- Upload text PDF, auto extract text, chunking, embedding and store into local Chroma vector database
- Natural language Q&A, return answer with source PDF name + page number
- Guardrail prompt to reduce LLM hallucination; refuse answer when no relevant content found
- Adjustable RAG hyperparameter: chunk size, chunk overlap, retrieval top-k
- Document list management: view / delete uploaded PDF
- Conversation history in current session

### Out of Scope (Current Version)
❌ Scan/image PDF OCR (planned as phase 2)
❌ Multi-user login & permission control (single user only)
❌ Auto generate full assignment answers
❌ Mobile native App

## System Architecture
```
PDF File → PDF Parser(pdfplumber) → Text Cleaning → Chunk Split → Embedding Model → Chroma Vector DB
                                                                           ↓
User Question → Query Rewrite → Vector Retrieval(top-k chunks) → Inject chunks into LLM Prompt → Answer with citation
```

### Tech Stack
- UI Framework: Streamlit
- PDF Parsing: pdfplumber
- RAG Framework: LlamaIndex / LangChain
- Vector Database: Chroma (local file storage, no server required)
- Embedding: OpenAI text-embedding or BGE-small (local embedding option)
- LLM: OpenAI GPT series / local open-source LLM (Qwen / Llama3)
- Language: Python 3.10+

## Quick Start
### 1. Environment Setup
Create virtual environment & install dependencies
```bash
python -m venv venv
source venv/bin/activate  # Mac / Linux
# venv\Scripts\activate   # Windows

pip install streamlit pdfplumber chromadb langchain langchain-openai python-dotenv
```

### 2. Env Configuration
Create `.env` file in root folder
```env
OPENAI_API_KEY=your-api-key-here
EMBEDDING_MODEL="text-embedding-3-small"
LLM_MODEL="gpt-3.5-turbo"
```

### 3. Run Application
```bash
streamlit run app.py
```
Open browser: [http://localhost:8501](http://localhost:8501)

## Project Structure
```
.
├── app.py                  # Main streamlit application entry
├── rag_engine.py           # Core RAG logic: parse, chunk, vector store, retrieval
├── prompt_template.py      # System prompt for anti-hallucination
├── .env                    # API key (gitignore this!)
├── .gitignore
├── README.md
├── COPILOT_PROMPT.md       # Requirement doc for Github Copilot
├── vector_db/              # Auto created chroma database folder
└── uploads/                # Temp uploaded pdf storage
```

## How to Use
1. Create new course knowledge base, input course name
2. Select target knowledge base
3. Upload text-based PDF lecture notes
4. Wait for parsing & embedding
5. Input your question in chat box
6. The answer will come with source document name and page number
> If no related content exists in knowledge base, system will explicitly tell you no relevant material found.

## Testing Strategy
1. Functional test: upload / delete PDF, switch knowledge base
2. Isolation test: verify different course knowledge base cannot cross-retrieve
3. Hallucination test: ask questions not present in current PDF, expect refusal response
4. Retrieval quality test: verify citation page matches original PDF text

## Risk & Limitation
1. Only support text PDF. Scanned image PDF cannot extract text.
2. Image embedded math formula inside PDF cannot be recognized.
3. Embedding and LLM API will consume token cost if use OpenAI API.
4. Retrieval quality depends on chunk size, overlap and document quality.

## Future Improvement (Phase 2)
- Add OCR to handle scanned PDF & formula image
- Support markdown / txt file import
- Export chat history to markdown
- Evaluation module: auto RAG quality assessment
- Support local open-source LLM without OpenAI API

## License
MIT

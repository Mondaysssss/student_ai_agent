# Copilot Project Spec: Personal Course RAG Knowledge Base
> You are a senior Python full-stack developer + AI engineer. Implement this project step by step, write clean, well-commented code.
> Project Goal: Build a single-user Streamlit Web RAG app for students to upload course PDF and ask questions on lecture notes.
> Follow the requirement strictly. Keep code modular, split into multiple files.

## Project Core Requirement
Build a local RAG system with Streamlit UI. User can create multiple separated knowledge bases for different university courses.
Each knowledge base is independent. Retrieval only runs inside selected knowledge base, NO cross-course search.

### Main Functional Requirement
1. Knowledge Base Management
    - Create new knowledge base, name it as course name (e.g. COMP4411 Machine Learning)
    - List all existed knowledge base
    - Switch between knowledge base
    - Delete knowledge base

2. PDF Upload & Document Processing
    - Upload text-based PDF file
    - Use pdfplumber to extract text and page number
    - Clean raw extracted text (remove redundant line breaks, weird whitespace)
    - Split text into chunks with configurable chunk size / chunk overlap
    - Generate embedding, store chunks + metadata(page number, doc name) into Chroma vector DB
    - List uploaded documents in current selected knowledge base
    - Delete single PDF document: remove its chunks from vector DB

3. Chat Q&A Module
    - Chat input box, chat history display on UI
    - User submit question → retrieve top-k relevant chunks from current knowledge base
    - Inject retrieved chunks into system prompt
    - Call LLM API to generate answer
    - Answer must attach citation: document name + page number
    - Anti-hallucination rule: If no relevant information in retrieved chunks, directly reply fixed sentence:
      `当前知识库内没有找到相关内容，请查阅PDF讲义。No relevant content found in current knowledge base, please check your PDF lecture note.`
    - DO NOT use external knowledge outside retrieved chunks.

4. Parameter Setting Panel in Sidebar
    Configurable parameters:
    - Chunk size (default: 1024)
    - Chunk overlap (default: 200)
    - Retrieval Top K (default:4)
    User can adjust these parameters and apply changes.

## System Prompt (Hardcode in prompt_template.py)
```
You are a course lecture QA assistant. You can ONLY use content from【Reference Context】to answer user question.
Rules:
1. If reference context has no relevant information, directly reply fixed sentence: 当前知识库内没有找到相关内容，请查阅PDF讲义。No relevant content found in current knowledge base, please check your PDF lecture note.
2. After your answer, cite source: Document Name + Page Number.
3. Use terminology same as lecture note. Answer in English if user question is English; Chinese question reply in Chinese.
4. Do NOT add knowledge outside reference context, do NOT fabricate definition or formula.

【Reference Context】
{context}

User Question: {question}
```

## File Structure to implement
```
.
├── app.py                  # Streamlit main page, sidebar, UI rendering, state management
├── rag_engine.py           # Core RAG class: pdf parse, chunk, embedding, chroma CRUD, retrieval
├── prompt_template.py      # Store system prompt string
├── .env                    # Store OPENAI_API_KEY, model config
├── .gitignore
├── README.md
├── COPILOT_PROMPT.md
├── vector_db/              # chroma persistent storage folder
└── uploads/                # temporary uploaded pdf storage
```

### File Responsibility Breakdown
1. `app.py`
- Streamlit UI, sidebar control
- Session state management: current selected knowledge base, chat history
- Call function from rag_engine.py
- Render chat messages, parameter input widgets

2. `rag_engine.py`
Create a class `CourseRAGEngine`
Methods:
- create_kb(kb_name)
- list_all_kb()
- delete_kb(kb_name)
- upload_and_ingest_pdf(kb_name, file_path, chunk_size, overlap)
- list_documents(kb_name)
- delete_document(kb_name, doc_name)
- retrieve_context(kb_name, query, top_k)
Wrap Chroma, embedding, pdfplumber logic here.

3. `prompt_template.py`
Only store the system prompt constant. Import into app.py when calling LLM.

## Technical Constraints
1. Use LangChain + Chroma + pdfplumber + Streamlit
2. Persistent Chroma storage, save to local ./vector_db folder
3. Single user only, no login system
4. Support mixed English / Chinese lecture notes
5. All metadata must preserve page number and document filename
6. Handle basic exception: pdf parsing error, empty document, API connection error, show friendly warning on streamlit UI

## Non-functional requirement
- Add try-except for every IO / API operation
- Write comments for key function
- Variable name clear, code readable
- Avoid hardcoding magic number; put default parameters as constants
- Print log info when parsing pdf / chunking / embedding

## What to implement step by step
1. First write rag_engine.py with CourseRAGEngine class, implement all CRUD for knowledge base and documents.
2. Write prompt_template.py
3. Write app.py streamlit UI, connect to rag_engine
4. Add error handling and warning message
5. Test basic workflow: create kb, upload pdf, chat, delete document/kb
6. Finally add sidebar parameter adjustment panel

## Do NOT implement these features
❌ Do not implement OCR / scanned image pdf parsing
❌ Do not implement multi-user authentication
❌ Do not implement cloud deployment logic
❌ Do not implement automatic assignment solving
❌ Do not add complex user permission

When you generate code, explain each file briefly. If you have design choices, comment them in code.

# Project Guidance: Local Course Lecture RAG

Build and maintain a single-user Streamlit app for course-isolated question answering over lecture PDFs. Preserve the decisions below.

## Requirements

- Create, list, switch, and delete course knowledge bases. Retrieval only uses the selected course.
- Extract text from PDFs page by page with pdfplumber; preserve page citations and source PDF files locally.
- Split normalized page text into character windows; avoid duplicate trailing chunks.
- Generate and store embeddings locally with the multilingual `BAAI/bge-m3` Sentence Transformers model. Use the same model for document chunks and user queries.
- Persist local vectors in Chroma. Deleting a PDF removes its local copy and all chunks; deleting a course removes its PDFs, metadata, and collection.
- Use the Gemini-compatible `google-genai` client at `https://api.lk888.ai` with `gem-3.8-flash` for answer generation by default.
- Send the retrieved lecture chunks and question to the chat provider for answer generation. Do not claim the entire RAG flow is offline.
- If no usable chunks are retrieved, use the fixed refusal in `config.py`. Never add outside knowledge to an answer.
- Chunk-size, overlap, and top-k controls apply as documented; changing chunk settings does not automatically rebuild existing documents.
- If ingestion fails and vector rollback also fails, retain a cleanup-required record and exclude it from retrieval.

## Confirmed Decisions

- The user supplies the provider key as `GEMINI_API_KEY` in a local `.env`; never commit or log it.
- `GEMINI_BASE_URL` defaults to `https://api.lk888.ai`; `GEMINI_MODEL` defaults to `gem-3.8-flash`.
- `LOCAL_EMBEDDING_MODEL` defaults to `BAAI/bge-m3`; cache downloaded weights under ignored `model_cache/`.
- PDF, course metadata, Chroma vectors, and embedding-model weights stay local. Retrieved text chunks and questions are sent to the chat provider.
- This is a local single-user app. Do not add authentication, OCR, cloud deployment, or assignment solving.
- Do not invent a similarity threshold. Weak matches can still be answered and this limitation should be documented.
- Use UUIDs for course/document IDs and keep documents isolated by course collection.
- Defaults: chunk size 1024 characters, overlap 200, maximum chunk size 1500, top-k 4.

## Modules

- `app.py`: Streamlit UI and session state.
- `rag_engine.py`: CRUD, PDF extraction, local embedding, Chroma retrieval, and remote chat generation.
- `prompt_template.py`: answer instructions.
- `config.py`: local paths, environment variables, and defaults.
- `.env.example`: blank credential template; `.env` must stay ignored by Git.
- `data/`, `uploads/`, `vector_db/`, and `model_cache/`: local data; all stay ignored by Git.

Handle expected file, model-download, local inference, and API failures with user-friendly messages. Keep credentials out of errors and logs. Do not change storage, deletion, or model behavior without asking the user.

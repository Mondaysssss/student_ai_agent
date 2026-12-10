"""Streamlit interface for a local, course-isolated lecture RAG app."""

from __future__ import annotations

import hashlib
import html
import logging
from typing import Any

import streamlit as st

from chat_store import ChatStore
from config import (
    DATA_DIR,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_TOP_K,
    MODEL_CACHE_DIR,
    MAX_CHUNK_SIZE,
    UPLOAD_DIR,
    VECTOR_DIR,
    get_gemini_settings,
)
from rag_engine import CourseRAGEngine

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

_EN = {
    "课程知识库": "Course Library", "新课程名称": "New course name", "例如：COMP4411 Machine Learning": "e.g. COMP4411 Machine Learning",
    "创建课程": "Create course", "先创建一个课程知识库。": "Create a course library to get started.",
    "当前课程": "Current course", "检索参数": "Retrieval settings", "分块大小（字符）": "Chunk size (characters)",
    "分块重叠（字符）": "Chunk overlap (characters)", "检索片段数量": "Retrieved passages",
    "分块参数仅应用于之后上传的 PDF；已有文档不会自动重建。": "Chunk settings apply only to PDFs uploaded from now on; existing documents are not rebuilt.",
    "讲义问答页": "Chat pages", "新问答页名称": "New chat page name", "留空则自动命名": "Leave blank for an automatic name",
    "新建问答页": "Create chat page", "创建问答页后即可开始一段独立对话。": "Create a chat page to start a separate conversation.",
    "当前问答页": "Current chat page", "删除当前问答页": "Delete current chat page", "删除课程": "Delete course",
    "删除当前课程": "Delete current course", "课程 PDF": "Course PDFs", "上传可提取文字的 PDF": "Upload text-based PDFs",
    "扫描件和图片中的文字暂不支持 OCR。": "Scanned PDFs and text in images are not supported yet.",
    "当前课程还没有 PDF。": "This course has no PDFs yet.", "讲义问答": "Lecture Q&A", "本页问题": "Questions on this page",
    "先在侧边栏新建一个问答页。": "Create a chat page in the sidebar first.", "输入关于当前课程讲义的问题": "Ask a question about this course's lecture notes",
    "允许模型用已有知识补充本题": "Allow the model to supplement this answer with its own knowledge",
    "开启后回答会分开列出课程文档依据和模型已有知识；不会联网搜索。": "When enabled, the answer separates course evidence from the model's knowledge. No web search is used.",
    "确认删除": "Confirm deletion", "取消": "Cancel", "删除": "Delete", "删除问答页“": "Delete chat page \"", "删除 PDF“": "Delete PDF \"", "删除课程“": "Delete course \"",
    "未知的删除操作。": "Unknown delete action.", "删除这组问答？": "Delete this Q&A turn?", "问题、回答和来源记录将一并删除。": "The question, answer, and source references will be deleted.",
    "该页面中的全部问答记录也会删除。": "All turns on this page will also be deleted.", "该文件和对应向量会删除，问答页与历史记录会保留。": "The PDF and its vectors will be deleted; chat pages and history will remain.",
    "该课程的 PDF、向量数据、问答页和全部聊天记录都会删除。": "This course's PDFs, vectors, chat pages, and all chat history will be deleted.",
    "无法读取问答页：{exc}": "Could not load chat pages: {exc}", "删除当前问答页": "Delete current chat page",
    "未配置 GEMINI_API_KEY。课程管理和本地向量化可用；聊天问答暂不可用。": "GEMINI_API_KEY is not configured. Course management and local embeddings are available, but chat is disabled.",
    "向量在本机生成；首次上传需要下载模型，时间取决于网络和电脑性能。": "Embeddings are generated locally. The model downloads during the first upload; time depends on your network and computer.",
    "当前课程还没有 PDF。": "This course has no PDFs yet.", " · 处理未完成，可删除后重试": " · Processing incomplete; delete and retry",
    "本页问题": "Questions on this page", "问答页已删除，请在侧边栏选择或新建问答页。": "This chat page was deleted. Select or create a page in the sidebar.",
    "当前问答页：{name}。本页记录会保存在本机，并与其他页面隔离。": "Current chat page: {name}. Its history is stored locally and isolated from other pages.",
    "删除这组问答": "Delete this Q&A turn", "正在生成回答；如果应用在此期间关闭，这条记录会标记为未完成。": "Generating an answer. If the app closes now, this turn will be marked interrupted.",
    "上次生成未完成。": "The previous response did not finish.", "回答服务发生错误。": "The answer service returned an error.",
    "讲义 + 模型已有知识": "Lecture + model knowledge", "仅依据课程讲义": "Course lecture only", "回答模式：{mode}": "Answer mode: {mode}",
    "课程文档：{file} · 第 {page} 页": "Course document: {file} · page {page}",
    "配置木子-Ai API Key 后即可提问；PDF 本地向量化不需要 API Key。": "Configure a Muzi-AI API key to ask questions. Local PDF embedding does not need an API key.",
    "无法保存问题：{exc}": "Could not save the question: {exc}", "正在检索讲义并生成回答…": "Searching the lecture and generating an answer…",
    "无法初始化本地数据目录，请检查项目文件夹权限和磁盘空间。": "Could not initialize local data. Check project folder permissions and available disk space.",
    "请从侧边栏创建课程知识库开始使用。": "Create a course library in the sidebar to get started.",
    "向量在本机生成；回答可选择只依据讲义，或额外使用模型已有知识。": "Embeddings are generated locally. Answers can use the lecture only or also the model's own knowledge.",
    "课程管理和本地向量化可用；聊天问答暂不可用。": "Course management and local embeddings are available, but chat is disabled.",
}


def tr(text: str) -> str:
    if st.session_state.get("language", "中文") != "English":
        return text
    result = _EN.get(text, text)
    for zh, en in _EN.items():
        result = result.replace("{" + zh + "}", "{" + en + "}")
    return result


@st.cache_resource
def get_engine() -> CourseRAGEngine:
    api_key, base_url, model, embedding_model = get_gemini_settings()
    return CourseRAGEngine(
        data_dir=DATA_DIR,
        upload_dir=UPLOAD_DIR,
        vector_dir=VECTOR_DIR,
        api_key=api_key,
        base_url=base_url,
        model=model,
        embedding_model=embedding_model,
        model_cache_dir=MODEL_CACHE_DIR,
    )


@st.cache_resource
def get_chat_store() -> ChatStore:
    return ChatStore(DATA_DIR / "chat_history.sqlite3")


def _ensure_state(knowledge_bases: list[dict[str, Any]]) -> None:
    defaults = {
        "current_kb_id": None,
        "chunk_size": DEFAULT_CHUNK_SIZE,
        "overlap": DEFAULT_CHUNK_OVERLAP,
        "top_k": DEFAULT_TOP_K,
        "processed_uploads": {},
        "uploader_generations": {},
        "confirm_delete_generation": 0,
        "active_chat_pages": {},
        "delete_request": None,
        "language": "中文",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    kb_ids = [kb["id"] for kb in knowledge_bases]
    if st.session_state.current_kb_id not in kb_ids:
        st.session_state.current_kb_id = kb_ids[0] if kb_ids else None
    if "kb_selector" not in st.session_state or st.session_state.kb_selector not in kb_ids:
        st.session_state.kb_selector = st.session_state.current_kb_id


def _request_delete(kind: str, **payload: str) -> None:
    st.session_state.delete_request = {"kind": kind, **payload}
    st.rerun()


def _perform_delete(engine: CourseRAGEngine, store: ChatStore, request: dict[str, str]) -> None:
    kind = request["kind"]
    if kind == "turn":
        store.delete_turn(request["turn_id"])
    elif kind == "page":
        store.delete_page(request["page_id"])
        active = st.session_state.active_chat_pages
        active[request["course_id"]] = None
    elif kind == "document":
        engine.delete_document(request["course_id"], request["doc_id"])
        st.session_state.uploader_generations[request["course_id"]] = (
            st.session_state.uploader_generations.get(request["course_id"], 0) + 1
        )
        st.session_state.processed_uploads = {
            signature: record
            for signature, record in st.session_state.processed_uploads.items()
            if record["doc_id"] != request["doc_id"]
        }
    elif kind == "course":
        engine.delete_kb(request["course_id"])
        store.delete_course(request["course_id"])
        st.session_state.processed_uploads = {
            signature: record
            for signature, record in st.session_state.processed_uploads.items()
            if record["kb_id"] != request["course_id"]
        }
        st.session_state.active_chat_pages.pop(request["course_id"], None)
        st.session_state.current_kb_id = None
        st.session_state.confirm_delete_generation += 1
    else:
        raise ValueError("未知的删除操作。")


def _delete_confirmation_dialog(engine: CourseRAGEngine, store: ChatStore) -> None:
    request = st.session_state.get("delete_request")
    if not request:
        return
    kind = request["kind"]
    labels = {
        "turn": (tr("删除这组问答？"), tr("问题、回答和来源记录将一并删除。")),
        "page": (f"{tr('删除问答页“')}{request['name']}\"?", tr("该页面中的全部问答记录也会删除。")),
        "document": (f"{tr('删除 PDF“')}{request['name']}\"?", tr("该文件和对应向量会删除，问答页与历史记录会保留。")),
        "course": (
            f"{tr('删除课程“')}{request['name']}\"?",
            tr("该课程的 PDF、向量数据、问答页和全部聊天记录都会删除。"),
        ),
    }
    title, description = labels[kind]
    st.warning(f"{title}\n\n{description}")
    confirm, cancel = st.columns(2)
    with confirm:
        if st.button(tr("确认删除"), type="primary", use_container_width=True):
            try:
                _perform_delete(engine, store, request)
                st.session_state.delete_request = None
                st.rerun()
            except Exception as exc:
                logger.exception("Delete action failed for kind=%s", kind)
                st.error(str(exc))
    with cancel:
        if st.button(tr("取消"), use_container_width=True):
            st.session_state.delete_request = None
            st.rerun()


def _render_chat_pages(store: ChatStore, kb_id: str) -> str | None:
    st.sidebar.divider()
    st.sidebar.subheader(tr("讲义问答页"))
    with st.sidebar.form(f"create_chat_page_{kb_id}", clear_on_submit=True):
        name = st.text_input(tr("新问答页名称"), placeholder=tr("留空则自动命名"))
        create_clicked = st.form_submit_button(tr("新建问答页"), use_container_width=True)
    if create_clicked:
        try:
            page = store.create_page(kb_id, name)
            st.session_state.active_chat_pages[kb_id] = page["id"]
            st.rerun()
        except Exception as exc:
            st.sidebar.error(str(exc))

    try:
        pages = store.list_pages(kb_id)
    except Exception as exc:
        st.sidebar.error(f"无法读取问答页：{exc}")
        return None
    if not pages:
        st.sidebar.caption(tr("创建问答页后即可开始一段独立对话。"))
        return None

    page_by_id = {page["id"]: page for page in pages}
    selector_key = f"chat_page_selector_{kb_id}"
    current_id = st.session_state.active_chat_pages.get(kb_id)
    if current_id not in page_by_id:
        current_id = pages[0]["id"]
        st.session_state.active_chat_pages[kb_id] = current_id
    if st.session_state.get(selector_key) not in page_by_id:
        st.session_state[selector_key] = current_id
    selected_id = st.sidebar.selectbox(
        tr("当前问答页"),
        options=[page["id"] for page in pages],
        format_func=lambda page_id: page_by_id[page_id]["name"],
        key=selector_key,
    )
    st.session_state.active_chat_pages[kb_id] = selected_id
    selected_page = page_by_id[selected_id]
    if st.sidebar.button(tr("删除当前问答页"), use_container_width=True):
        _request_delete("page", page_id=selected_id, course_id=kb_id, name=selected_page["name"])
    return selected_id


def _render_sidebar(engine: CourseRAGEngine, store: ChatStore, has_api_key: bool) -> str | None:
    st.sidebar.selectbox("Language", ["中文", "English"], key="language")
    st.sidebar.header(tr("课程知识库"))
    try:
        knowledge_bases = engine.list_all_kb()
    except Exception as exc:
        st.sidebar.error(str(exc))
        knowledge_bases = []
    _ensure_state(knowledge_bases)

    with st.sidebar.form("create_course_form", clear_on_submit=True):
        course_name = st.text_input(tr("新课程名称"), placeholder=tr("例如：COMP4411 Machine Learning"))
        create_clicked = st.form_submit_button(tr("创建课程"), use_container_width=True)
    if create_clicked:
        try:
            created = engine.create_kb(course_name)
            st.session_state.current_kb_id = created["id"]
            st.session_state.kb_selector = created["id"]
            st.rerun()
        except Exception as exc:
            st.sidebar.error(str(exc))

    if not knowledge_bases:
        st.sidebar.info(tr("先创建一个课程知识库。"))
        return None

    labels = {kb["id"]: kb["name"] for kb in knowledge_bases}
    selected_kb_id = st.sidebar.selectbox(
        tr("当前课程"),
        options=list(labels),
        format_func=lambda kb_id: labels.get(kb_id, kb_id),
        key="kb_selector",
    )
    st.session_state.current_kb_id = selected_kb_id

    st.sidebar.subheader(tr("检索参数"))
    if "chunk_size_widget" not in st.session_state:
        st.session_state.chunk_size_widget = int(st.session_state.chunk_size)
    chunk_size = st.sidebar.number_input(
        tr("分块大小（字符）"), min_value=128, max_value=MAX_CHUNK_SIZE,
        step=128, key="chunk_size_widget",
    )
    overlap_default = min(int(st.session_state.overlap), int(chunk_size) - 1)
    if "overlap_widget" not in st.session_state or st.session_state.overlap_widget >= int(chunk_size):
        st.session_state.overlap_widget = overlap_default
    overlap = st.sidebar.number_input(
        tr("分块重叠（字符）"), min_value=0, max_value=int(chunk_size) - 1,
        step=16, key="overlap_widget",
    )
    if "top_k_widget" not in st.session_state:
        st.session_state.top_k_widget = int(st.session_state.top_k)
    top_k = st.sidebar.number_input(
        tr("检索片段数量"), min_value=1, max_value=20, step=1, key="top_k_widget",
    )
    st.session_state.chunk_size = int(chunk_size)
    st.session_state.overlap = int(overlap)
    st.session_state.top_k = int(top_k)
    st.sidebar.caption(tr("分块参数仅应用于之后上传的 PDF；已有文档不会自动重建。"))

    page_id = _render_chat_pages(store, selected_kb_id)
    st.sidebar.divider()
    st.sidebar.subheader(tr("删除课程"))
    if st.sidebar.button(tr("删除当前课程"), use_container_width=True):
        _request_delete(
            "course", course_id=selected_kb_id, name=labels.get(selected_kb_id, "当前课程")
        )

    if not has_api_key:
        st.sidebar.warning("未配置 GEMINI_API_KEY。课程管理和本地向量化可用；聊天问答暂不可用。")
    return selected_kb_id


def _render_documents(engine: CourseRAGEngine, kb_id: str) -> None:
    st.subheader(tr("课程 PDF"))
    st.caption(tr("向量在本机生成；首次上传需要下载模型，时间取决于网络和电脑性能。"))
    uploaded_files = st.file_uploader(
        tr("上传可提取文字的 PDF"),
        type=["pdf"],
        accept_multiple_files=True,
        key=f"pdf_uploader_{kb_id}_{st.session_state.uploader_generations.get(kb_id, 0)}",
        help=tr("扫描件和图片中的文字暂不支持 OCR。"),
    )
    for uploaded_file in uploaded_files or []:
        file_bytes = uploaded_file.getvalue()
        signature = hashlib.sha256(
            kb_id.encode("utf-8") + uploaded_file.name.encode("utf-8") + file_bytes
        ).hexdigest()
        if signature in st.session_state.processed_uploads:
            continue
        with st.spinner(f"正在处理 {uploaded_file.name}…"):
            try:
                document = engine.upload_and_ingest_pdf(
                    kb_id=kb_id,
                    file_name=uploaded_file.name,
                    file_bytes=file_bytes,
                    chunk_size=st.session_state.chunk_size,
                    overlap=st.session_state.overlap,
                )
                st.session_state.processed_uploads[signature] = {
                    "kb_id": kb_id,
                    "doc_id": document["id"],
                }
                st.success(
                    f"已添加 {document['file_name']}，共 {document['page_count']} 页、"
                    f"{document['chunk_count']} 个片段。"
                )
            except Exception as exc:
                st.error(str(exc))

    try:
        documents = engine.list_documents(kb_id)
    except Exception as exc:
        st.error(str(exc))
        return
    if not documents:
        st.caption(tr("当前课程还没有 PDF。"))
        return

    for document in documents:
        left, right = st.columns([5, 1])
        with left:
            status = "" if document.get("status", "ready") == "ready" else " · 处理未完成，可删除后重试"
            st.write(
                f"**{document['file_name']}** · {document['page_count']} 页 · "
                f"{document['chunk_count']} 个片段{status}"
            )
        with right:
            if st.button(tr("删除"), key=f"delete_doc_{document['id']}"):
                _request_delete(
                    "document", course_id=kb_id, doc_id=document["id"], name=document["file_name"]
                )


def _render_turn_navigation(store: ChatStore, page_id: str) -> list[dict[str, Any]]:
    turns = store.list_turns(page_id)
    successful = [turn for turn in turns if turn["status"] == "answered"]
    if successful:
        st.sidebar.markdown(f"**{tr('本页问题')}**")
        for turn in successful:
            label = html.escape(turn["question"].strip().replace("\n", " "))
            if len(label) > 34:
                label = label[:33] + "…"
            st.sidebar.markdown(
                f'<div style="margin:0.2rem 0"><a href="#turn-{turn["id"]}" '
                f'title="{html.escape(turn["question"], quote=True)}">{label}</a></div>',
                unsafe_allow_html=True,
            )
    return turns


def _render_chat(engine: CourseRAGEngine, store: ChatStore, kb_id: str, page_id: str | None, has_api_key: bool) -> None:
    st.subheader(tr("讲义问答"))
    if page_id is None:
        st.info(tr("先在侧边栏新建一个问答页。"))
        return

    page = store.get_page(page_id)
    if page is None:
        st.info(tr("问答页已删除，请在侧边栏选择或新建问答页。"))
        return
        st.caption(tr("当前问答页：{name}。本页记录会保存在本机，并与其他页面隔离。").format(name=page["name"]))
    turns = _render_turn_navigation(store, page_id)

    for turn in turns:
        st.markdown(f'<div id="turn-{turn["id"]}"></div>', unsafe_allow_html=True)
        title_col, delete_col = st.columns([12, 1])
        with title_col:
            st.markdown(f"### {turn['question']}")
        with delete_col:
            if st.button("✕", key=f"delete_turn_{turn['id']}", help=tr("删除这组问答")):
                _request_delete("turn", turn_id=turn["id"])
        with st.chat_message("assistant"):
            if turn["status"] == "pending":
                st.info(tr("正在生成回答；如果应用在此期间关闭，这条记录会标记为未完成。"))
            elif turn["status"] == "interrupted":
                st.warning(turn["answer"] or tr("上次生成未完成。"))
            elif turn["status"] == "error":
                st.error(turn["answer"] or tr("回答服务发生错误。"))
            else:
                st.markdown(turn["answer"])
                mode_label = tr("讲义 + 模型已有知识") if turn["use_model_knowledge"] else tr("仅依据课程讲义")
                st.caption(tr("回答模式：{mode}").format(mode=mode_label))
                for source in turn.get("sources", []):
                    st.caption(tr("课程文档：{file} · 第 {page} 页").format(file=source["file_name"], page=source["page_number"]))

    if not has_api_key:
        st.info(tr("配置木子-Ai API Key 后即可提问；PDF 本地向量化不需要 API Key。"))
        return

    use_model_knowledge = st.checkbox(
        tr("允许模型用已有知识补充本题"),
        value=False,
        key=f"model_knowledge_{page_id}",
        help=tr("开启后回答会分开列出课程文档依据和模型已有知识；不会联网搜索。"),
    )
    question = st.chat_input(tr("输入关于当前课程讲义的问题"))
    if not question:
        return

    try:
        turn_id = store.create_pending_turn(page_id, question, use_model_knowledge)
    except Exception as exc:
        st.error(f"无法保存问题：{exc}")
        return

    previous_turns = [turn for turn in turns if turn["status"] == "answered"]
    try:
        with st.spinner(tr("正在检索讲义并生成回答…")):
            result = engine.answer_question(
                kb_id,
                question,
                st.session_state.top_k,
                use_model_knowledge=use_model_knowledge,
                history=previous_turns,
            )
        store.finish_turn(
            turn_id,
            result["answer"],
            result.get("sources", []),
            result.get("status", "answered"),
        )
    except Exception as exc:
        logger.error("Question handling failed (%s)", type(exc).__name__)
        store.finish_turn(turn_id, str(exc), [], "error")
    st.rerun()


def main() -> None:
    st.set_page_config(page_title="课程讲义知识库", page_icon="📚", layout="wide")
    st.title(tr("📚 课程讲义知识库"))
    st.caption(tr("向量在本机生成；回答可选择只依据讲义，或额外使用模型已有知识。"))

    api_key, _, _, _ = get_gemini_settings()
    try:
        engine = get_engine()
        store = get_chat_store()
    except Exception:
        logger.exception("Could not initialize local application storage")
        st.error(tr("无法初始化本地数据目录，请检查项目文件夹权限和磁盘空间。"))
        return

    kb_id = _render_sidebar(engine, store, bool(api_key))
    if kb_id is None:
        st.info("请从侧边栏创建课程知识库开始使用。")
    else:
        page_id = st.session_state.active_chat_pages.get(kb_id)
        _render_documents(engine, kb_id)
        st.divider()
        _render_chat(engine, store, kb_id, page_id, bool(api_key))

    if st.session_state.get("delete_request"):
        st.dialog(tr("确认删除"))(_delete_confirmation_dialog)(engine, store)


if __name__ == "__main__":
    main()

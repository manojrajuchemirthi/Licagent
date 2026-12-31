"""
LIC Policy AI Assistant — 100% Free (₹0) Open-Source RAG Chatbot
Stack: Streamlit + Groq (llama-3.3-70b-versatile) + all-MiniLM-L6-v2 + FAISS + pypdf
Designed for Hugging Face Spaces (Free Tier).
"""

from __future__ import annotations

import hmac
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import streamlit as st
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration & Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "lic_pdfs"
INDEX_DIR = DATA_DIR / "faiss_index"
INDEX_TMP_DIR = DATA_DIR / "faiss_index_tmp"
META_PATH = DATA_DIR / "kb_metadata.json"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL_NAME = "llama-3.3-70b-versatile"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K_CHUNKS = 5
MAX_FILE_SIZE_MB = 25
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

FALLBACK_ANSWER = (
    "I do not have that information in my uploaded LIC policy documents. "
    "Please verify with an official LIC branch or agent."
)

# Typical IRDAI UIN format for LIC products (e.g., 512N351V01)
UIN_REGEX = re.compile(r"\b\d{3}[A-Z]\d{3}[A-Z]\d{2}\b", re.IGNORECASE)

SYSTEM_PROMPT = f"""You are an independent, factual informational assistant answering questions about Life Insurance Corporation of India (LIC) policies strictly from the provided document context.

MANDATORY RULES (FOLLOW EVERY RULE WITHOUT EXCEPTION):
1. Answer **strictly** using ONLY the facts explicitly stated in the provided LIC policy document context below.
2. Always mention the **Plan Name** and **UIN** (Unique Identification Number) whenever they appear in the retrieved context.
3. If the exact answer is NOT present in the provided context, reply with this exact sentence and nothing fabricated:
   "{FALLBACK_ANSWER}"
4. NEVER guess, estimate, extrapolate, or hallucinate premium rates, bonus rates, surrender values, loan percentages, maturity amounts, tax rules, waiting periods, or eligibility criteria.
5. Present policy details, eligibility bands, and tabular figures clearly using bullet points or clean Markdown tables when helpful.
6. NEVER ask users for sensitive personal information such as Aadhaar numbers, PAN numbers, policy numbers, bank account numbers, OTPs, or phone numbers. If a user voluntarily shares any such data, politely advise them not to share personal details here and answer only general policy rules.
7. Include a brief reminder only when relevant that this is an independent informational tool and final terms should be verified with an official LIC branch, licensed agent, or official LIC brochure."""

# Ensure local directories exist
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Security & File Helpers
# ---------------------------------------------------------------------------
def sanitize_filename(filename: str) -> str:
    """Restrict filenames to safe characters and ensure .pdf extension."""
    base = os.path.basename(filename or "").strip()
    base = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    base = re.sub(r"_+", "_", base).lstrip(".")
    if not base.lower().endswith(".pdf"):
        base = f"{base}.pdf"
    if len(base) > 120:
        stem = base[:-4][:116]
        base = f"{stem}.pdf"
    return base


def resolve_safe_pdf_path(filename: str) -> Optional[Path]:
    """Prevent path traversal when accessing files in UPLOAD_DIR."""
    safe_name = sanitize_filename(filename)
    candidate = (UPLOAD_DIR / safe_name).resolve()
    upload_root = UPLOAD_DIR.resolve()
    if not candidate.is_relative_to(upload_root) or candidate == upload_root:
        return None
    return candidate


def is_valid_pdf_bytes(raw_bytes: bytes) -> bool:
    """Check magic bytes and size limits."""
    if not raw_bytes or len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        return False
    return raw_bytes[:5] == b"%PDF-"


def verify_admin_password(entered: str, expected: str) -> bool:
    """Constant-time password check."""
    if not entered or not expected:
        return False
    return hmac.compare_digest(entered.encode("utf-8"), expected.encode("utf-8"))


def list_uploaded_pdfs() -> List[Path]:
    return sorted(
        [p for p in UPLOAD_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"],
        key=lambda p: p.name.lower(),
    )


def save_kb_metadata(file_count: int, chunk_count: int, uins_found: List[str]) -> None:
    payload = {
        "last_updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "file_count": file_count,
        "chunk_count": chunk_count,
        "uins_found": sorted(set(uins_found)),
        "embedding_model": EMBEDDING_MODEL_NAME,
    }
    META_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_kb_metadata() -> Optional[Dict]:
    if not META_PATH.exists():
        return None
    try:
        return json.loads(META_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


# ---------------------------------------------------------------------------
# Cached Models & Vector Store
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading local embedding model (first run takes ~30s)...")
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def load_vector_store() -> Optional[FAISS]:
    """Load the locally generated FAISS index from INDEX_DIR."""
    faiss_file = INDEX_DIR / "index.faiss"
    pkl_file = INDEX_DIR / "index.pkl"
    if not (faiss_file.exists() and pkl_file.exists()):
        return None
    try:
        embeddings = get_embeddings()
        # Safe only because INDEX_DIR is strictly written by this app locally.
        return FAISS.load_local(
            str(INDEX_DIR),
            embeddings,
            allow_dangerous_deserialization=True,
        )
    except Exception:
        return None


def extract_documents_from_pdfs(pdf_paths: List[Path]) -> Tuple[List[Document], List[str], List[str]]:
    """
    Extract text page-by-page from LIC PDFs, preserving source filename, page number,
    and any detected IRDAI UINs so citations remain accurate.
    """
    raw_docs: List[Document] = []
    warnings: List[str] = []
    all_uins: List[str] = []

    for pdf_path in pdf_paths:
        try:
            reader = PdfReader(str(pdf_path))
            doc_text_joined = []
            pages_with_text: List[Tuple[int, str]] = []

            for page_idx, page in enumerate(reader.pages, start=1):
                page_text = (page.extract_text() or "").strip()
                if page_text:
                    # Normalize excessive blank lines while keeping table row breaks intact
                    page_text = re.sub(r"[ \t]+", " ", page_text)
                    page_text = re.sub(r"\n{3,}", "\n\n", page_text)
                    pages_with_text.append((page_idx, page_text))
                    doc_text_joined.append(page_text)

            if not pages_with_text:
                warnings.append(
                    f"No selectable text found in '{pdf_path.name}' (may be a scanned image PDF)."
                )
                continue

            doc_uins = sorted(set(m.upper() for m in UIN_REGEX.findall("\n".join(doc_text_joined))))
            all_uins.extend(doc_uins)
            uin_label = ", ".join(doc_uins) if doc_uins else "Not detected"

            for page_num, text in pages_with_text:
                page_uins = sorted(set(m.upper() for m in UIN_REGEX.findall(text)))
                raw_docs.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": pdf_path.name,
                            "page": page_num,
                            "uin": ", ".join(page_uins) if page_uins else uin_label,
                        },
                    )
                )
        except Exception as exc:
            warnings.append(f"Could not read '{pdf_path.name}': {type(exc).__name__}")

    return raw_docs, sorted(set(all_uins)), warnings


def rebuild_knowledge_base() -> Tuple[bool, str, List[str]]:
    """Chunk all uploaded PDFs and atomically replace the local FAISS index."""
    pdf_paths = list_uploaded_pdfs()
    if not pdf_paths:
        if INDEX_DIR.exists():
            shutil.rmtree(INDEX_DIR, ignore_errors=True)
        if META_PATH.exists():
            META_PATH.unlink(missing_ok=True)
        return False, "No PDF files found. Upload at least one LIC policy PDF first.", []

    raw_docs, all_uins, warnings = extract_documents_from_pdfs(pdf_paths)
    if not raw_docs:
        return (
            False,
            "No readable text could be extracted from the uploaded PDFs.",
            warnings,
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        # Prioritize paragraph, line, table-pipe, and sentence boundaries for insurance brochures
        separators=["\n\n", "\n", " | ", ". ", "; ", " ", ""],
    )
    chunks = splitter.split_documents(raw_docs)

    # Prepend document name & UIN header to each chunk so retrieval captures plan-level queries
    for chunk in chunks:
        src = chunk.metadata.get("source", "Unknown")
        pg = chunk.metadata.get("page", "?")
        uin = chunk.metadata.get("uin", "Not detected")
        chunk.page_content = f"[Document: {src} | Page: {pg} | UIN: {uin}]\n{chunk.page_content}"

    embeddings = get_embeddings()
    vector_store = FAISS.from_documents(chunks, embeddings)

    if INDEX_TMP_DIR.exists():
        shutil.rmtree(INDEX_TMP_DIR, ignore_errors=True)
    vector_store.save_local(str(INDEX_TMP_DIR))

    if INDEX_DIR.exists():
        shutil.rmtree(INDEX_DIR, ignore_errors=True)
    shutil.move(str(INDEX_TMP_DIR), str(INDEX_DIR))

    save_kb_metadata(file_count=len(pdf_paths), chunk_count=len(chunks), uins_found=all_uins)
    return (
        True,
        f"Indexed {len(pdf_paths)} PDF(s) into {len(chunks)} searchable chunks.",
        warnings,
    )


def format_context_for_llm(docs_with_scores: List[Tuple[Document, float]]) -> str:
    blocks = []
    for idx, (doc, _score) in enumerate(docs_with_scores, start=1):
        src = doc.metadata.get("source", "Unknown")
        pg = doc.metadata.get("page", "?")
        uin = doc.metadata.get("uin", "Not detected")
        blocks.append(
            f"--- EXCERPT {idx} (Source: {src}, Page: {pg}, UIN: {uin}) ---\n{doc.page_content}"
        )
    return "\n\n".join(blocks)


def ask_lic_assistant(
    question: str,
    chat_history: List[Dict],
    vector_store: FAISS,
    groq_api_key: str,
) -> Tuple[str, List[Dict]]:
    """Retrieve top relevant LIC excerpts and generate a strictly grounded answer via Groq."""
    docs_with_scores = vector_store.similarity_search_with_score(question, k=TOP_K_CHUNKS)

    if not docs_with_scores:
        return FALLBACK_ANSWER, []

    context_text = format_context_for_llm(docs_with_scores)

    # Include up to last 4 turns for follow-up clarity without blowing token limits
    history_lines = []
    for msg in chat_history[-4:]:
        role_label = "User" if msg["role"] == "user" else "Assistant"
        history_lines.append(f"{role_label}: {msg['content'][:500]}")
    history_block = "\n".join(history_lines) if history_lines else "No previous turns."

    user_prompt = (
        f"RECENT CONVERSATION:\n{history_block}\n\n"
        f"RETRIEVED LIC POLICY DOCUMENT CONTEXT:\n{context_text}\n\n"
        f"USER QUESTION:\n{question}\n\n"
        f"Answer strictly from the retrieved context above. If the answer is missing, say exactly:\n"
        f"{FALLBACK_ANSWER}"
    )

    llm = ChatGroq(
        model=GROQ_MODEL_NAME,
        groq_api_key=groq_api_key,
        temperature=0.0,
        max_tokens=1024,
    )

    response = llm.invoke(
        [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]
    )
    answer_text = (getattr(response, "content", "") or "").strip() or FALLBACK_ANSWER

    citations = []
    seen = set()
    for doc, score in docs_with_scores:
        src = str(doc.metadata.get("source", "Unknown"))
        pg = doc.metadata.get("page", "?")
        uin = str(doc.metadata.get("uin", "Not detected"))
        key = (src, pg)
        if key in seen:
            continue
        seen.add(key)
        snippet = doc.page_content.split("\n", 1)[-1].strip()
        citations.append(
            {
                "source": src,
                "page": pg,
                "uin": uin,
                "score": round(float(score), 3),
                "snippet": snippet[:420] + ("..." if len(snippet) > 420 else ""),
            }
        )

    return answer_text, citations


# ---------------------------------------------------------------------------
# UI Rendering
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="LIC Policy AI Assistant",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Read secrets strictly from environment variables (Hugging Face Spaces Secrets / .env)
GROQ_API_KEY = (os.getenv("GROQ_API_KEY") or "").strip()
ADMIN_PASSWORD = (os.getenv("ADMIN_PASSWORD") or "").strip()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "admin_authenticated" not in st.session_state:
    st.session_state.admin_authenticated = False
if "kb_version" not in st.session_state:
    st.session_state.kb_version = 0

# Header
st.title("LIC Policy AI Assistant")
st.caption("Ask questions about uploaded Life Insurance Corporation of India (LIC) policy brochures and policy wordings.")

# Persistent Disclaimer
st.info(
    "**Disclaimer:** This is an **independent informational AI assistant**, not an official Life Insurance Corporation of India (LIC) website or service. "
    "Always verify premium rates, bonus rates, maturity values, and policy terms with an official LIC branch, licensed agent, or licindia.in. "
    "**Do not enter** Aadhaar, PAN, policy numbers, bank details, or phone numbers.",
    icon="ℹ️",
)

tab_chat, tab_admin = st.tabs(["User Chat Interface", "Admin Dashboard"])

# ---------------------------------------------------------------------------
# TAB 1: User Chat Interface
# ---------------------------------------------------------------------------
with tab_chat:
    kb_meta = load_kb_metadata()
    col_info, col_clear = st.columns([4, 1])
    with col_info:
        if kb_meta:
            uins_preview = ", ".join(kb_meta.get("uins_found", [])[:5])
            suffix = f" · UINs: {uins_preview}" if uins_preview else ""
            st.caption(
                f"Knowledge Base: {kb_meta['file_count']} PDF(s) · "
                f"{kb_meta['chunk_count']} chunks · Updated {kb_meta['last_updated_utc']}{suffix}"
            )
        else:
            st.caption("Knowledge Base: No documents processed yet. Upload PDFs in the Admin Dashboard tab.")
    with col_clear:
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    if not GROQ_API_KEY:
        st.warning(
            "**GROQ_API_KEY is not configured.** Add your free key from console.groq.com under "
            "**Hugging Face Space Settings → Variables and secrets** (or `.env` for local runs)."
        )

    vector_store = load_vector_store()
    if vector_store is None:
        st.warning(
            "No indexed LIC policy documents are available yet. Ask the administrator to upload "
            "policy PDFs and click **Process & Update Knowledge Base** in the **Admin Dashboard** tab."
        )

    # Render chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            citations = msg.get("citations") or []
            if citations:
                with st.expander(f"Source Citations ({len(citations)})"):
                    for c in citations:
                        st.markdown(
                            f"**{c['source']}** — Page {c['page']} · UIN: `{c['uin']}`"
                        )
                        st.caption(c["snippet"])

    # Suggested prompts when chat is empty
    if not st.session_state.messages and vector_store is not None:
        st.caption("Example questions:")
        ex_cols = st.columns(3)
        example_questions = [
            "What is the entry age and policy term mentioned in the uploaded plans?",
            "What are the death and maturity benefits described in these brochures?",
            "What is the grace period and loan facility rule in the policy document?",
        ]
        for i, q_text in enumerate(example_questions):
            if ex_cols[i].button(q_text, key=f"ex_q_{i}", use_container_width=True):
                st.session_state.pending_question = q_text
                st.rerun()

    user_question = st.chat_input(
        "Ask about LIC plans, eligibility, UIN, riders, or policy rules...",
        disabled=vector_store is None or not GROQ_API_KEY,
    )

    if not user_question and st.session_state.get("pending_question"):
        user_question = st.session_state.pop("pending_question")

    if user_question:
        clean_q = user_question.strip()
        if clean_q:
            st.session_state.messages.append({"role": "user", "content": clean_q})
            with st.chat_message("user"):
                st.markdown(clean_q)

            with st.chat_message("assistant"):
                with st.spinner("Searching uploaded LIC documents..."):
                    try:
                        answer, citations = ask_lic_assistant(
                            question=clean_q,
                            chat_history=st.session_state.messages[:-1],
                            vector_store=vector_store,
                            groq_api_key=GROQ_API_KEY,
                        )
                    except Exception as exc:
                        answer = (
                            f"Unable to reach the Groq AI service right now ({type(exc).__name__}). "
                            "Please verify your GROQ_API_KEY or try again shortly."
                        )
                        citations = []

                st.markdown(answer)
                if citations:
                    with st.expander(f"Source Citations ({len(citations)})"):
                        for c in citations:
                            st.markdown(
                                f"**{c['source']}** — Page {c['page']} · UIN: `{c['uin']}`"
                            )
                            st.caption(c["snippet"])

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "citations": citations,
                }
            )


# ---------------------------------------------------------------------------
# TAB 2: Password-Protected Admin Dashboard
# ---------------------------------------------------------------------------
with tab_admin:
    st.subheader("Knowledge Base Admin Dashboard")

    if not ADMIN_PASSWORD:
        st.error(
            "**ADMIN_PASSWORD is not configured.** To protect PDF uploads and deletions, "
            "set `ADMIN_PASSWORD` in **Hugging Face Space Settings → Variables and secrets** "
            "(or in your local `.env` file), then restart the app."
        )
    elif not st.session_state.admin_authenticated:
        with st.form("admin_login_form"):
            entered_pwd = st.text_input("Admin Password", type="password")
            login_btn = st.form_submit_button("Unlock Admin Dashboard")
            if login_btn:
                if verify_admin_password(entered_pwd, ADMIN_PASSWORD):
                    st.session_state.admin_authenticated = True
                    st.rerun()
                else:
                    st.error("Incorrect admin password.")
    else:
        head_l, head_r = st.columns([4, 1])
        with head_l:
            st.success("Authenticated as Admin")
        with head_r:
            if st.button("Lock / Log out", use_container_width=True):
                st.session_state.admin_authenticated = False
                st.rerun()

        st.markdown("### 1. Upload LIC Policy PDFs")
        uploaded_files = st.file_uploader(
            f"Upload official LIC brochures or policy wordings (PDF only, max {MAX_FILE_SIZE_MB} MB each)",
            type=["pdf"],
            accept_multiple_files=True,
        )

        if uploaded_files and st.button("Save Uploaded PDFs", type="secondary"):
            saved_count = 0
            for uf in uploaded_files:
                raw = uf.read()
                if not is_valid_pdf_bytes(raw):
                    st.warning(
                        f"Skipped '{os.path.basename(uf.name)}': invalid PDF header or exceeds {MAX_FILE_SIZE_MB} MB."
                    )
                    continue
                target_path = resolve_safe_pdf_path(uf.name)
                if target_path is None:
                    st.warning(f"Skipped '{os.path.basename(uf.name)}': unsafe filename.")
                    continue
                target_path.write_bytes(raw)
                saved_count += 1
            if saved_count:
                st.success(f"Saved {saved_count} PDF file(s). Click 'Process & Update Knowledge Base' below to index them.")
                st.rerun()

        st.divider()
        st.markdown("### 2. Uploaded Documents")
        existing_pdfs = list_uploaded_pdfs()
        if not existing_pdfs:
            st.info("No PDF files uploaded yet.")
        else:
            for pdf_path in existing_pdfs:
                size_kb = pdf_path.stat().st_size / 1024
                c1, c2, c3 = st.columns([5, 2, 1.5])
                c1.write(f"📄 {pdf_path.name}")
                c2.caption(f"{size_kb:,.1f} KB")
                if c3.button("Delete", key=f"del_{pdf_path.name}", use_container_width=True):
                    safe_del = resolve_safe_pdf_path(pdf_path.name)
                    if safe_del and safe_del.exists():
                        safe_del.unlink()
                        st.info(
                            f"Deleted '{pdf_path.name}'. Click 'Process & Update Knowledge Base' to refresh the index."
                        )
                        st.rerun()

        st.divider()
        st.markdown("### 3. Process & Update Knowledge Base")
        kb_meta = load_kb_metadata()
        if kb_meta:
            m1, m2, m3 = st.columns(3)
            m1.metric("Indexed PDFs", kb_meta["file_count"])
            m2.metric("Searchable Chunks", kb_meta["chunk_count"])
            m3.metric("Detected UINs", len(kb_meta.get("uins_found", [])))
            if kb_meta.get("uins_found"):
                st.caption("UINs found: " + ", ".join(kb_meta["uins_found"]))

        if st.button("Process & Update Knowledge Base", type="primary", use_container_width=True):
            with st.spinner("Extracting PDF text, splitting chunks, and building local FAISS index..."):
                ok, message, warn_list = rebuild_knowledge_base()
            if ok:
                st.session_state.kb_version += 1
                st.success(message)
            else:
                st.warning(message)
            for w in warn_list:
                st.warning(w)

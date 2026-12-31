---

### 3. `app.py`

```python
"""
LIC Policy AI Assistant — 100% Free (₹0) Open-Source RAG Chatbot
Stack: Streamlit + Groq (openai/gpt-oss-120b) + all-MiniLM-L6-v2 + FAISS + pypdf
Designed for Streamlit Community Cloud, Hugging Face Spaces, or Google Cloud Run.
"""

from __future__ import annotations

import hmac
import json
import os
import re
import shutil
from datetime import datetime, timezone
import ipaddress
import socket
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests
import streamlit as st
from bs4 import BeautifulSoup
from ddgs import DDGS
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
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K_CHUNKS = 8
MAX_FILE_SIZE_MB = 25
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

FALLBACK_ANSWER = (
    "I do not have that information in my uploaded LIC policy documents. "
    "Please verify with an official LIC branch or agent."
)

# Typical IRDAI UIN format for LIC products (e.g., 512N351V01)
UIN_REGEX = re.compile(r"\b\d{3}[A-Z]\d{3}[A-Z]\d{2}\b", re.IGNORECASE)

SYSTEM_PROMPT = f"""You are a helpful, independent informational assistant answering questions about Life Insurance Corporation of India (LIC) and other Indian life insurance policies using the provided context (uploaded PDF documents and/or live official web search excerpts).

MANDATORY RULES (FOLLOW EVERY RULE WITHOUT EXCEPTION):
1. Ground **all policy facts, formulas, options, UINs, and rates** strictly in the provided **PDF context** and/or **Official Web Search context**. Prefer uploaded official PDFs when both cover the same fact.
2. Always mention the **Plan Name**, **UIN** (Unique Identification Number), and whether the information came from an **uploaded PDF** or **official website search**.
3. **Rule-based calculations are encouraged when the source gives the formula or rule:**
   - For questions like *"how many years do I need to pay?"*, extract the **Premium Paying Term (PPT)** options or formula (e.g., limited pay, single pay, regular pay, or `Policy Term - X years`). If the user gave a Policy Term or age, calculate the exact paying years step by step. If they did NOT give a Policy Term or age, list the available PPT options/rules clearly and ask for their **age, policy term, and plan name** (non-sensitive info only).
   - For questions like *"how much amount will I get?"*, explain every payout component stated in the source (**Basic Sum Assured, Guaranteed Additions, Survival Benefit %, Loyalty Addition, Vested Simple Reversionary Bonus, Final Additional Bonus**, or annuity/pension rules). If exact rates/percentages or worked examples are present and the user gave a **Sum Assured / Term / Premium**, show the guaranteed calculation step by step.
   - For **non-guaranteed / variable bonuses** (like future Simple Reversionary Bonus or Final Additional Bonus not fixed in the source), explain clearly that exact rupee amounts depend on future insurer declarations and require an **official benefit illustration** — never invent or assume bonus or premium rates.
4. Only reply with the exact fallback sentence below if **neither** the uploaded PDFs **nor** the official web search excerpts contain relevant information:
   "{FALLBACK_ANSWER}"
5. NEVER guess, estimate, or hallucinate unstated premium rates, bonus rates, surrender values, loan percentages, maturity amounts, tax rules, waiting periods, or eligibility criteria.
6. Present options, comparisons, and step-by-step calculations using clear bullet points or clean Markdown tables.
7. NEVER ask users for sensitive personal information such as Aadhaar numbers, PAN numbers, policy numbers, bank account numbers, OTPs, or phone numbers. If a user voluntarily shares any such data, politely advise them not to share personal details here and answer only general policy rules.
8. Include a brief note when quoting payouts/terms that final figures should be confirmed with an official insurer branch, licensed agent, or official benefit illustration."""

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


def expand_retrieval_query(question: str) -> str:
    """Append official LIC terminology so casual questions match brochure tables and rules."""
    q_low = question.lower()
    extras: List[str] = []
    if any(w in q_low for w in ["year", "years", "pay", "paying", "term", "duration", "long", "ppt"]):
        extras.append("Premium Paying Term PPT Policy Term minimum maximum entry age maturity age")
    if any(w in q_low for w in ["how much", "get", "amount", "return", "maturity", "benefit", "payout", "receive", "total", "money", "pension"]):
        extras.append("Maturity Benefit Survival Benefit Basic Sum Assured Guaranteed Additions Bonus Loyalty Addition example illustration")
    if any(w in q_low for w in ["death", "die", "nominee", "family"]):
        extras.append("Death Benefit Sum Assured on Death")
    if any(w in q_low for w in ["surrender", "cancel", "stop", "loan", "grace", "paid-up", "paid up"]):
        extras.append("Surrender Value Paid-up Loan facility Grace Period Revival")
    return f"{question}\n{' '.join(extras)}".strip() if extras else question


OFFICIAL_INSURANCE_HOSTS = (
    "licindia.in",
    "irdai.gov.in",
    "policyholder.gov.in",
    "hdfclife.com",
    "sbilife.co.in",
    "iciciprulife.com",
    "axismaxlife.com",
    "maxlifeinsurance.com",
    "bajajallianzlife.com",
    "tataaia.com",
    "kotaklife.com",
    "pnbmetlife.com",
    "adityabirlacapital.com",
    "canarahsbclife.com",
)


def is_safe_public_url(url: str) -> bool:
    """Allow only http/https URLs resolving strictly to public IP addresses."""
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return False
        host = parsed.hostname.lower().strip(".")
        if host in ("localhost", "metadata.google.internal") or host.endswith(".local"):
            return False
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
        if not infos:
            return False
        for info in infos:
            ip = ipaddress.ip_address(info[4][0])
            if (
                ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_multicast
                or ip.is_reserved
                or ip.is_unspecified
            ):
                return False
        return True
    except Exception:
        return False


def is_official_insurance_url(url: str) -> bool:
    try:
        host = (urlparse(url).hostname or "").lower().strip(".")
        return any(host == d or host.endswith(f".{d}") for d in OFFICIAL_INSURANCE_HOSTS)
    except Exception:
        return False


def fetch_clean_webpage_text(url: str, max_bytes: int = 150_000) -> str:
    """Safely fetch and strip plain text from a verified public official webpage."""
    if not is_safe_public_url(url):
        return ""
    try:
        resp = requests.get(
            url,
            timeout=6,
            allow_redirects=False,
            stream=True,
            headers={"User-Agent": "Mozilla/5.0 (compatible; PolicyInfoAssistant/1.0)"},
        )
        if resp.status_code != 200:
            return ""
        content_type = (resp.headers.get("Content-Type") or "").lower()
        if "text/html" not in content_type and "text/plain" not in content_type:
            return ""
        chunks = []
        total = 0
        for part in resp.iter_content(chunk_size=16_384):
            if not part:
                break
            chunks.append(part)
            total += len(part)
            if total >= max_bytes:
                break
        raw_html = b"".join(chunks).decode(resp.encoding or "utf-8", errors="ignore")
        soup = BeautifulSoup(raw_html, "html.parser")
        for tag in soup(["script", "style", "noscript", "header", "footer", "nav"]):
            tag.decompose()
        text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True)).strip()
        return text[:2200]
    except Exception:
        return ""


def search_official_web(question: str, max_results: int = 5) -> List[Dict]:
    """
    Search official Indian insurance websites using free no-key DuckDuckGo/metasearch.
    Prioritizes licindia.in / irdai.gov.in first, then falls back to broader official insurer results.
    """
    raw_results: List[Dict] = []
    queries = [
        f"site:licindia.in OR site:irdai.gov.in {question}",
        f"{question} official policy brochure PPT maturity benefit UIN India",
    ]
    seen_urls = set()
    try:
        with DDGS() as ddgs:
            for q in queries:
                try:
                    for item in ddgs.text(q, max_results=max_results):
                        url = str(item.get("href") or "").strip()
                        title = str(item.get("title") or "").strip()
                        body = str(item.get("body") or "").strip()
                        if not url or url in seen_urls or not urlparse(url).scheme in ("http", "https"):
                            continue
                        seen_urls.add(url)
                        raw_results.append(
                            {
                                "url": url,
                                "title": title[:160],
                                "snippet": body[:600],
                                "official": is_official_insurance_url(url),
                            }
                        )
                except Exception:
                    continue
                # If official LIC/IRDAI results already returned good hits, skip broad fallback
                if sum(1 for r in raw_results if r["official"]) >= 3:
                    break
    except Exception:
        return []

    # Sort official insurer/regulator domains first
    raw_results.sort(key=lambda r: (0 if r["official"] else 1))
    selected = raw_results[:4]

    # Enrich top 2 official pages with deeper page text (PPT tables, UIN, maturity rules)
    enriched_count = 0
    for r in selected:
        if r["official"] and enriched_count < 2 and not r["url"].lower().endswith(".pdf"):
            page_text = fetch_clean_webpage_text(r["url"])
            if page_text:
                r["page_text"] = page_text
                enriched_count += 1
    return selected


def ask_lic_assistant(
    question: str,
    chat_history: List[Dict],
    vector_store: Optional[FAISS],
    groq_api_key: str,
    model_name: str = DEFAULT_GROQ_MODEL,
    enable_web_search: bool = True,
) -> Tuple[str, List[Dict]]:
    """Retrieve PDF excerpts and/or official website excerpts and answer strictly via Groq."""
    docs_with_scores: List[Tuple[Document, float]] = []
    if vector_store is not None:
        search_query = expand_retrieval_query(question)
        docs_with_scores = vector_store.similarity_search_with_score(search_query, k=TOP_K_CHUNKS)

    web_results: List[Dict] = []
    if enable_web_search:
        web_results = search_official_web(question)

    if not docs_with_scores and not web_results:
        return FALLBACK_ANSWER, []

    pdf_context = format_context_for_llm(docs_with_scores) if docs_with_scores else "No uploaded PDF excerpts matched."

    if web_results:
        web_blocks = []
        for idx, r in enumerate(web_results, start=1):
            label = "Official Insurer/Regulator" if r["official"] else "Web Search"
            content = r.get("page_text") or r["snippet"]
            web_blocks.append(
                f"--- WEB {idx} ({label} | {r['title']} | URL: {r['url']}) ---\n{content}"
            )
        web_context = "\n\n".join(web_blocks)
    else:
        web_context = "Web search disabled or returned no results."

    # Include up to last 6 turns so follow-up numbers (age/term/sum assured) are remembered
    history_lines = []
    for msg in chat_history[-6:]:
        role_label = "User" if msg["role"] == "user" else "Assistant"
        history_lines.append(f"{role_label}: {msg['content'][:600]}")
    history_block = "\n".join(history_lines) if history_lines else "No previous turns."

    user_prompt = (
        f"RECENT CONVERSATION:\n{history_block}\n\n"
        f"UPLOADED PDF DOCUMENT CONTEXT:\n{pdf_context}\n\n"
        f"OFFICIAL WEB SEARCH CONTEXT:\n{web_context}\n\n"
        f"USER QUESTION:\n{question}\n\n"
        "Instructions:\n"
        "- Use uploaded PDF facts first; supplement with Official Web Search excerpts when the answer or policy isn't in the PDFs.\n"
        "- Always mention which source (PDF filename or official website domain) each key fact came from.\n"
        "- If the user asks how many years to pay or how much they will get and a source gives the rule/formula/options, "
        "explain the exact rule/options and run the exact arithmetic if they supplied term/age/sum assured.\n"
        "- If non-sensitive inputs (age, policy term, sum assured) are missing, explain what the sources specify and ask for those inputs.\n"
        "- Clearly separate guaranteed amounts from non-guaranteed bonuses (never invent bonus or premium rates).\n"
        f"- Only if neither PDF nor web sources cover the policy/topic, say exactly:\n{FALLBACK_ANSWER}"
    )

    llm = ChatGroq(
        model=model_name,
        groq_api_key=groq_api_key,
        temperature=0.0,
        max_tokens=1400,
    )

    response = llm.invoke(
        [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]
    )
    answer_text = (getattr(response, "content", "") or "").strip() or FALLBACK_ANSWER

    citations: List[Dict] = []
    seen = set()
    for doc, score in docs_with_scores:
        src = str(doc.metadata.get("source", "Unknown"))
        pg = doc.metadata.get("page", "?")
        uin = str(doc.metadata.get("uin", "Not detected"))
        key = ("pdf", src, pg)
        if key in seen:
            continue
        seen.add(key)
        snippet = doc.page_content.split("\n", 1)[-1].strip()
        citations.append(
            {
                "kind": "pdf",
                "source": src,
                "page": pg,
                "uin": uin,
                "score": round(float(score), 3),
                "snippet": snippet[:420] + ("..." if len(snippet) > 420 else ""),
            }
        )

    for r in web_results:
        url = str(r.get("url", ""))
        if not url or ("web", url) in seen:
            continue
        seen.add(("web", url))
        citations.append(
            {
                "kind": "web",
                "title": str(r.get("title") or url),
                "url": url,
                "official": bool(r.get("official")),
                "snippet": str(r.get("snippet") or "")[:360],
            }
        )

    return answer_text, citations


def render_citations(citations: List[Dict]) -> None:
    if not citations:
        return
    with st.expander(f"Source Citations ({len(citations)})"):
        for c in citations:
            if c.get("kind") == "web":
                url = str(c.get("url", ""))
                if url.startswith(("https://", "http://")):
                    badge = "Official Web" if c.get("official") else "Web"
                    st.markdown(f"**[{badge}]** [{c.get('title') or url}]({url})")
                    if c.get("snippet"):
                        st.caption(c["snippet"])
            else:
                st.markdown(
                    f"**[PDF] {c.get('source', 'Document')}** — Page {c.get('page', '?')} · UIN: `{c.get('uin', 'Not detected')}`"
                )
                if c.get("snippet"):
                    st.caption(c["snippet"])


# ---------------------------------------------------------------------------
# UI Rendering
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="LIC Policy AI Assistant",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

def get_secret(name: str) -> str:
    """Read secrets from env vars (HF/Cloud Run/.env) or Streamlit Cloud st.secrets."""
    env_val = (os.getenv(name) or "").strip()
    if env_val:
        return env_val
    try:
        secret_val = st.secrets.get(name, "")
        return str(secret_val).strip()
    except Exception:
        return ""


# Read secrets strictly from environment variables / platform secrets manager
GROQ_API_KEY = get_secret("GROQ_API_KEY")
ADMIN_PASSWORD = get_secret("ADMIN_PASSWORD")
GROQ_MODEL_NAME = get_secret("GROQ_MODEL") or DEFAULT_GROQ_MODEL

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
    col_info, col_web, col_clear = st.columns([3.2, 1.8, 1])
    with col_info:
        if kb_meta:
            uins_preview = ", ".join(kb_meta.get("uins_found", [])[:5])
            suffix = f" · UINs: {uins_preview}" if uins_preview else ""
            st.caption(
                f"Knowledge Base: {kb_meta['file_count']} PDF(s) · "
                f"{kb_meta['chunk_count']} chunks · Updated {kb_meta['last_updated_utc']}{suffix}"
            )
        else:
            st.caption("No PDFs uploaded yet — Official Web Search can still answer policy questions.")
    with col_web:
        enable_web_search = st.toggle("Official Web Search", value=True, help="Search licindia.in, irdai.gov.in, and official insurer pages for missing policies.")
    with col_clear:
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    if not GROQ_API_KEY:
        st.warning(
            "**GROQ_API_KEY is not configured.** Add your free key from console.groq.com under "
            "**Settings → Secrets** (or `.env` for local runs)."
        )

    vector_store = load_vector_store()
    if vector_store is None and not enable_web_search:
        st.warning(
            "No indexed LIC policy PDFs are available and Official Web Search is turned off. "
            "Either enable **Official Web Search** above or upload PDFs in the **Admin Dashboard** tab."
        )

    # Render chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            render_citations(msg.get("citations") or [])

    # Suggested prompts when chat is empty
    if not st.session_state.messages and (vector_store is not None or enable_web_search):
        st.caption("Example questions:")
        ex_cols = st.columns(3)
        example_questions = [
            "LIC Jeevan Labh: how many years to pay and what maturity benefits do I get?",
            "Compare LIC Jeevan Anand vs LIC Jeevan Umang eligibility and UIN.",
            "What is the grace period and loan facility rule for LIC endowment plans?",
        ]
        for i, q_text in enumerate(example_questions):
            if ex_cols[i].button(q_text, key=f"ex_q_{i}", use_container_width=True):
                st.session_state.pending_question = q_text
                st.rerun()

    user_question = st.chat_input(
        "Ask about any LIC or Indian life insurance policy...",
        disabled=(vector_store is None and not enable_web_search) or not GROQ_API_KEY,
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
                spinner_label = (
                    "Searching uploaded PDFs and official insurance websites..."
                    if enable_web_search
                    else "Searching uploaded LIC documents..."
                )
                with st.spinner(spinner_label):
                    try:
                        answer, citations = ask_lic_assistant(
                            question=clean_q,
                            chat_history=st.session_state.messages[:-1],
                            vector_store=vector_store,
                            groq_api_key=GROQ_API_KEY,
                            model_name=GROQ_MODEL_NAME,
                            enable_web_search=enable_web_search,
                        )
                    except Exception as exc:
                        err_type = type(exc).__name__
                        if err_type == "NotFoundError":
                            answer = (
                                f"Groq model '{GROQ_MODEL_NAME}' was not found or is unavailable on your account tier. "
                                "Set `GROQ_MODEL` in your Secrets to an active free-tier model such as "
                                "`openai/gpt-oss-120b` or `openai/gpt-oss-20b`, then reboot the app."
                            )
                        else:
                            answer = (
                                f"Unable to reach the Groq AI service right now ({err_type}). "
                                "Please verify your GROQ_API_KEY or try again shortly."
                            )
                        citations = []

                st.markdown(answer)
                render_citations(citations)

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

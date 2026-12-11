"""
app.py - the Streamlit interface. Run with:  streamlit run app.py
"""
import html
import os
import time

import streamlit as st

import rag

st.set_page_config(page_title="Course Tutor", page_icon="📚", layout="centered")

# ----------------------------------------------------------------------------
# Look and feel (colors come from .streamlit/config.toml, this adds the rest)
# ----------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;700&display=swap');
.stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3,
.stChatInput textarea { font-family: 'Manrope', sans-serif; }
h1 { letter-spacing: -0.02em; }
.chip { display: inline-block; padding: 2px 10px; margin: 2px 6px 2px 0;
        border-radius: 999px; background: #D5EAEC; color: #0B5B63;
        font-size: 0.78rem; font-weight: 500; }
[data-testid="stChatMessage"] { background: transparent; }
</style>
""",
    unsafe_allow_html=True,
)


def show_sources(passages):
    """Small chips (file + page) and an expander with the exact passages used."""
    seen, chips = set(), []
    for p in passages:
        key = (p["source"], p["page"])
        if key not in seen:
            seen.add(key)
            chips.append(f'<span class="chip">{html.escape(p["source"])} p.{p["page"]}</span>')
    st.markdown("".join(chips), unsafe_allow_html=True)
    with st.expander("Passages used"):
        for p in passages:
            st.caption(f'{p["source"]}, page {p["page"]}')
            st.write(p["text"])


# ----------------------------------------------------------------------------
# Sidebar: choose a course and index its PDFs
# ----------------------------------------------------------------------------
try:
    courses = rag.list_courses()
except Exception as e:
    st.error(f"Impossible de charger les cours : {e}")
    courses = []

with st.sidebar:
    st.header("Courses")
    if not courses:
        st.info("Create one folder per course inside `courses/` and put its PDFs in it.")
        st.stop()

    course = st.selectbox("Course", courses)
    pdfs = sorted(p.name for p in (rag.COURSES_DIR / course).glob("*.pdf"))
    try:
        chunks = rag.indexed_chunks(course)
    except Exception as e:
        st.warning(f"Impossible de lire l'index pour ce cours : {e}")
        chunks = 0
    st.caption(f"{len(pdfs)} PDF files in this course")

    label = "Re-index PDFs" if chunks else "Index PDFs"
    if st.button(label, type="primary", disabled=not pdfs):
        bar = st.progress(0.0)
        try:
            stats = rag.index_course(course, on_progress=lambda p, msg: bar.progress(p, text=msg))
            st.success(f"Indexed {stats['chunks']} chunks from {stats['files']} files.")
            if stats["empty_pages"]:
                st.warning(f"{stats['empty_pages']} pages had no text (scanned images?) and were skipped.")
        except Exception as e:
            st.error(f"Indexing failed: {e}")
        chunks = rag.indexed_chunks(course)

    st.divider()
    st.subheader("🔑 LLM API Key")

    # A key pre-configured via env var or Streamlit Cloud Settings → Secrets
    # means visitors don't need to paste their own.
    configured_key = os.getenv("LLM_API_KEY")
    if not configured_key:
        try:
            configured_key = st.secrets.get("LLM_API_KEY")
        except Exception:
            configured_key = None

    if configured_key:
        st.success("Using API key from environment / Streamlit secrets.")
        user_key = st.text_input(
            "Override with your own key (optional)",
            type="password",
            help="Your key stays in this browser session only and is never saved."
        )
        api_key = user_key or configured_key
    else:
        user_key = st.text_input(
            "Enter your Groq API key",
            type="password",
            help="Get a free key at https://console.groq.com. "
                 "It stays in this session only — never saved to disk or GitHub."
        )
        api_key = user_key
        if not user_key:
            st.warning(
                "No LLM API key found. Paste your Groq key above, or add "
                "LLM_API_KEY to Streamlit Cloud Settings → Secrets."
            )
st.title(course)
st.caption("Ask anything about this course. Answers come from your PDFs only.")

if chunks == 0:
    st.info("Add PDFs to this course's folder." if not pdfs else "Click **Index PDFs** in the sidebar to start.")
    st.stop()

# A working LLM key is required before anyone can ask questions.
if not api_key:
    st.info("👈 Enter your Groq API key in the sidebar to start asking questions.")
    st.stop()

# One separate conversation per course, kept while the page stays open.
if "chats" not in st.session_state:
    st.session_state.chats = {}
history = st.session_state.chats.setdefault(course, [])

for m in history:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            show_sources(m["sources"])

if question := st.chat_input(f"Ask about {course}"):
    past = [{"role": m["role"], "content": m["content"]} for m in history]
    history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.status("Traitement de votre question…", expanded=True) as status:
                t0 = time.perf_counter()
                st.write("🔍 Recherche des passages pertinents…")
                passages, stream = rag.answer(course, question, past, api_key=api_key)
                t1 = time.perf_counter()
                st.write(f"✍️ Génération de la réponse… ({t1 - t0:.1f}s de recherche)")
                text = st.write_stream(rag.stream_text(stream))
                t2 = time.perf_counter()
                status.update(
                    label=f"Réponse prête ({t2 - t0:.1f}s total)",
                    state="complete",
                    expanded=False,
                )
        except Exception as e:
            st.error(f"Impossible d'obtenir une réponse : {e}")
            history.pop()  # remove the unanswered question
        else:
            show_sources(passages)
            history.append({"role": "assistant", "content": text, "sources": passages})

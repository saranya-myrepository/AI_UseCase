import os
import streamlit as st

from models.llm import get_chat_model
from models.embeddings import get_embedding_model
from utils.rag_utils import build_vector_store, retrieve_chunks
from utils.web_search import web_search
from utils.chat_utils import build_system_prompt, get_chat_response
from templates.components import (
    get_main_header,
    get_sidebar_branding,
    get_status_badge,
    get_source_tag,
    get_footer
)

st.set_page_config(
    page_title="BFSI Intelligence Assistant",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)


def load_css(filepath: str):
    """Read external CSS file and inject into Streamlit"""
    try:
        # Build absolute path relative to app.py location
        base_dir = os.path.dirname(os.path.abspath(__file__))
        abs_path = os.path.join(base_dir, filepath)
        with open(abs_path, "r") as f:
            css = f.read()
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    except Exception as e:
        print(f"[CSS] Failed to load stylesheet: {str(e)}")

load_css("static/style.css")


@st.cache_resource(show_spinner="Loading BFSI knowledge base...")
def load_vector_store():
    """
    Build FAISS vector index from docs/ folder.
    Invokes build_vector_store() from utils/rag_utils.py.
    Embedding model from models/embeddings.py is called inside.
    Cached — runs only once per session.
    """
    try:
        return build_vector_store()
    except Exception as e:
        st.error(f"Knowledge base failed to load: {str(e)}")
        return None, []


@st.cache_resource(show_spinner="Initializing AI model...")
def load_chat_model():
    """
    Initialize Groq LLM from models/llm.py.
    Cached — runs only once per session.
    """
    try:
        return get_chat_model()
    except Exception as e:
        st.error(f"AI model failed to initialize: {str(e)}")
        return None



vector_index, vector_chunks = load_vector_store()
chat_model = load_chat_model()


with st.sidebar:
    st.markdown(get_sidebar_branding(), unsafe_allow_html=True)
    st.divider()

    st.markdown("**Settings**")

    response_mode = st.radio(
        "Response Mode",
        ["Concise", "Detailed"],
        help="Concise: 2-3 sentences. Detailed: full explanation."
    )

    st.markdown("")
    use_rag = st.toggle(
        "Document Knowledge (RAG)",
        value=True,
        help="Search RBI, NHB, PMAY documents."
    )
    use_web = st.toggle(
        "Live Web Search",
        value=False,
        help="Fetch live rates and RBI news."
    )

    st.divider()
    st.markdown("**System Status**")

    kb_ok = vector_index is not None
    model_ok = chat_model is not None

    st.markdown(
        get_status_badge("Knowledge Base", kb_ok),
        unsafe_allow_html=True
    )
    st.markdown(
        get_status_badge("AI Model", model_ok),
        unsafe_allow_html=True
    )

    st.divider()

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("")
    st.markdown(get_footer(), unsafe_allow_html=True)



if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello. I am your BFSI assistant. You can ask about RBI guidelines, housing finance regulations, loan eligibility, or PMAY schemes."
        }
    ]


st.markdown(
    get_main_header(
        "BFSI Intelligence Assistant",
        "Ask about RBI guidelines · Home loan policies · LTV ratios · "
        "PMAY schemes · CIBIL scores · NHB regulations"
    ),
    unsafe_allow_html=True
)

if not chat_model:
    st.error(
        "AI model not loaded. "
        "Check your GROQ_API_KEY in the .env file."
    )
    st.stop()


m1, m2, m3, m4 = st.columns(4)
m1.metric("Documents", "3 loaded" if vector_index else "0 loaded")
m2.metric("LLM Model", "LLaMA3-8B")
m3.metric("Response", response_mode)
m4.metric("Web Search", "ON" if use_web else "OFF")

st.markdown("---")


if not st.session_state.messages:
    st.markdown("#### Try asking:")
    col1, col2 = st.columns(2)
    samples = [
        "What is the LTV ratio for home loans above Rs 75 lakhs?",
        "What documents are needed for a home loan?",
        "Explain PMAY eligibility criteria in detail",
        "What CIBIL score is needed for a home loan?",
    ]
    for i, q in enumerate(samples):
        col = col1 if i % 2 == 0 else col2
        if col.button(q, use_container_width=True):
            st.session_state.messages.append({"role": "user", "content": q})
            st.rerun()
    st.markdown("---")


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


if prompt := st.chat_input("Ask about RBI guidelines, home loans, PMAY..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    context = ""
    source = "general knowledge"

    
    if use_rag and vector_index is not None:
        try:
            chunks = retrieve_chunks(prompt, vector_index, vector_chunks)
            if chunks:
                context = "\n\n".join(chunks)
                source = "BFSI document knowledge base"
        except Exception as e:
            st.warning(f"Document search issue: {str(e)}")

    
    if use_web or not context:
        try:
            with st.spinner("Searching the web..."):
                context = web_search(prompt)
                source = "live web search"
        except Exception as e:
            st.warning(f"Web search issue: {str(e)}")

    
    system_prompt = build_system_prompt(response_mode, context, source)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            # Bug fix: filter out any messages with None content
            # Original error: HumanMessage content.str Input should be valid string
            clean_messages = [
                msg for msg in st.session_state.messages
                if msg.get("content") is not None
                and isinstance(msg.get("content"), str)
                and msg.get("content").strip() != ""
            ]
            response = get_chat_response(
                chat_model,
                clean_messages,
                system_prompt
            )
            st.markdown(response)
            st.markdown(
                get_source_tag(source, response_mode),
                unsafe_allow_html=True
            )

    st.session_state.messages.append(
        {"role": "assistant", "content": response}
    )
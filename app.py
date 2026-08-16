import streamlit as st

from agents.chat_agent import chat_with_gemini
from agents.planner import planner_agent
from graph.workflow import graph

from rag.pdf_loader import extract_text_from_pdf
from rag.text_splitter import split_text
from rag.vector_store import store_chunks

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="NexusAI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.main {
    padding-top: 20px;
}

.block-container {
    padding-top: 2rem;
}

.stButton > button {
    width: 100%;
    border-radius: 10px;
    height: 45px;
}

.agent-box {
    padding: 15px;
    border-radius: 12px;
    margin-bottom: 10px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.title("🚀 NexusAI")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "💬 Chat",
            "🧠 Planner",
            "🌍 Search",
            "📄 Documents",
            "📝 Summary",
            "⚙️ Settings"
        ]
    )


# =========================================================
# CHAT
# =========================================================

if page == "💬 Chat":

    st.title("💬 NexusAI Chat")

    st.caption(
        "Powered by Gemini + LangGraph + Tavily"
    )

    query = st.chat_input("Ask anything...")

    if query:

        with st.chat_message("user"):
            st.write(query)

        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                try:

                    state = graph.invoke({
                        "query": query
                    })

                    if "planner_output" in state:

                        st.write("### 🧠 Planner Decision")

                        st.code(
                            state["planner_output"]
                        )

                except Exception as e:

                    st.warning(
                        f"Planner unavailable: {e}"
                    )

                answer = chat_with_gemini(query)

                st.write(answer)


# =========================================================
# PLANNER
# =========================================================

elif page == "🧠 Planner":

    st.title("🧠 Planner Agent")

    st.info(
        "Planner Agent decides which agents should handle the task."
    )

    planner_query = st.text_area(
        "Enter your task"
    )

    if st.button("Run Planner"):

        if planner_query:

            with st.spinner(
                "Planner is thinking..."
            ):

                result = planner_agent(
                    planner_query
                )

            st.success(
                "Planning Completed"
            )

            st.code(result)

        else:

            st.warning(
                "Please enter a task."
            )


# =========================================================
# SEARCH
# =========================================================

elif page == "🌍 Search":

    st.title("🌍 Search Agent")

    st.info(
        "Search Agent uses Tavily for web search."
    )

    search_query = st.text_input(
        "Search the Web"
    )

    if st.button("Search"):

        if search_query:

            st.info(
                "Tavily search integration is ready for the next stage."
            )

        else:

            st.warning(
                "Enter a search query."
            )


# =========================================================
# DOCUMENTS
# =========================================================
elif page == "📄 Documents":

    st.title("📄 Document Center")

    st.write(
        "Upload your PDF and prepare it for AI question answering."
    )

    uploaded_files = st.file_uploader(
        "Upload PDF Documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded_files:

        st.success(
            f"✅ {len(uploaded_files)} PDF file(s) uploaded."
        )

        for uploaded_file in uploaded_files:

            st.write(
                f"📄 **{uploaded_file.name}**"
            )

            # Save PDF
            pdf_path = f"uploads/{uploaded_file.name}"

            with open(pdf_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            # Extract PDF text
            text = extract_text_from_pdf(pdf_path)

            st.success(
                "✅ PDF text extracted successfully!"
            )

            # Split text into chunks
            chunks = split_text(text)

            st.success(
                f"✂️ PDF split into {len(chunks)} chunks!"
            )

            # Store chunks in ChromaDB
            store_chunks(chunks)

            st.success(
                "🧠 Document chunks stored in ChromaDB!"
            )

            # Preview first chunk
            st.subheader(
                "📖 Text Preview"
            )

            if chunks:

                st.text_area(
                    "First Chunk",
                    chunks[0],
                    height=250
                )

            else:

                st.warning(
                    "No readable text found in this PDF."
                )


# =========================================================
# SUMMARY
# =========================================================

elif page == "📝 Summary":

    st.title("📝 Summary Agent")

    text = st.text_area(
        "Paste text to summarize"
    )

    if st.button("Generate Summary"):

        if text:

            with st.spinner(
                "Generating Summary..."
            ):

                summary = chat_with_gemini(
                    f"""
                    Summarize the following text clearly
                    and concisely:

                    {text}
                    """
                )

            st.success(
                "✅ Summary Generated"
            )

            st.write(summary)

        else:

            st.warning(
                "Please enter some text."
            )
# =========================================================
# SETTINGS
# =========================================================

elif page == "⚙️ Settings":

    st.title("⚙️ Settings")

    model = st.selectbox(
        "Select AI Model",
        [
            "gemini-2.5-flash",
            "gemini-2.5-pro"
        ]
    )

    temperature = st.slider(
        "Temperature",
        0.0,
        1.0,
        0.2
    )

    st.info(
        f"Model: {model}"
    )

    st.info(
        f"Temperature: {temperature}"
    )

    if st.button(
        "Save Settings"
    ):

        st.success(
            "✅ Settings Saved"
        )
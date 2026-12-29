import os

API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8000"
)

API_URL = f"{API_BASE_URL}/ask"

import streamlit as st
import requests


# -----------------------------------
# 1. PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="Climate Research Assistant",
    page_icon="🌍",
    layout="wide"
)


# -----------------------------------
# 2. API CONFIGURATION
# -----------------------------------




# -----------------------------------
# 3. PAGE HEADER
# -----------------------------------

st.title("🌍 Climate Research Assistant")

st.markdown(
    """
    Ask questions about climate, energy and technology.

    Your answers are generated locally using:
    **Qwen 2.5 + BGE-M3 + PostgreSQL**
    """
)

st.divider()


# -----------------------------------
# 4. CHAT HISTORY
# -----------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if "sources" in message:

            with st.expander("View sources"):

                for source in message["sources"]:

                    st.markdown(
                        f"""
                        - **{source['document']}**
                        - Page: {source['page']}
                        - Similarity: {source['similarity']:.4f}
                        """
                    )


# -----------------------------------
# 5. USER INPUT
# -----------------------------------

question = st.chat_input(
    "Ask something about batteries, energy storage, climate tech..."
)


# -----------------------------------
# 6. SEND QUESTION TO FASTAPI
# -----------------------------------

if question:

    # Display user question
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Call API
    with st.chat_message("assistant"):

        with st.spinner("Searching documents and generating answer..."):

            try:

                response = requests.post(
                    API_URL,
                    json={"question": question},
                    timeout=180
                )

                response.raise_for_status()

                result = response.json()

                answer = result["answer"]
                sources = result["sources"]

                st.markdown(answer)

                # Display sources
                with st.expander("View sources"):

                    for source in sources:

                        st.markdown(
                            f"""
                            **Document:** {source['document']}
                            **Page:** {source['page']}
                            **Similarity:** {source['similarity']:.4f}
                            """
                        )

                # Save assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except requests.exceptions.RequestException as error:

                st.error(
                    f"Could not connect to the RAG API: {error}"
                )


# -----------------------------------
# 7. SIDEBAR
# -----------------------------------

with st.sidebar:

    st.subheader("Document management")

    uploaded_file = st.file_uploader(
        "Upload a PDF",
        type=["pdf"]
    )

    if uploaded_file is not None:

        if st.button("Process document"):

            with st.spinner("Processing PDF..."):

                try:
                    response = requests.post(
                        f"{API_BASE_URL}/documents",
                        files={
                            "file": (
                                uploaded_file.name,
                                uploaded_file.getvalue(),
                                "application/pdf"
                            )
                        },
                        timeout=600
                    )

                    response.raise_for_status()
                    result = response.json()

                    st.success(
                        f"Successfully processed {result['filename']}"
                    )

                    st.write(
                        f"Chunks indexed: {result['chunks']}"
                    )

                except requests.exceptions.RequestException as error:
                    st.error(f"Upload failed: {error}")

    st.divider()

    st.title("About")

    st.markdown("""
    **Climate Research Assistant**

    A local AI assistant for querying
    climate and energy documents.

    **Architecture**
    - Qwen 2.5 3B
    - BGE-M3
    - PostgreSQL + pgvector
    - FastAPI
    - Streamlit
    """)

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

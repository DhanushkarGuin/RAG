import streamlit as st
import requests

BACKEND_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="RAG Chatbot", layout="centered")

st.title("Chat with your document")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

user_id = st.text_input("Enter User ID", placeholder="e.g. user_123")

uploaded_files = st.file_uploader(
    "Upload documents [pdf, docx or txt]",
    accept_multiple_files=True,
    type=["pdf", "docx", "txt"]
)

if st.button("Upload & Index"):
    if not user_id:
        st.warning("Enter user ID first")
    elif not uploaded_files:
        st.warning("Upload at least one document")
    else:
        files = [("files", f) for f in uploaded_files]
        data = {"user_id": user_id}

        with st.spinner("Uploading & indexing..."):
            r = requests.post(
                f"{BACKEND_URL}/upload",
                files=files,
                data=data
            )

        if r.status_code == 200:
            st.success("Documents indexed successfully!")
        else:
            st.error(r.text)

st.divider()

st.subheader("💬 Chat")

# Display previous messages
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input box (bottom style input)
if prompt := st.chat_input("Ask something about your documents..."):
    if not user_id:
        st.warning("Enter user ID first.")
    else:
        # Add user message to history
        st.session_state.chat_history.append({
            "role": "user",
            "content": prompt
        })

        with st.chat_message("user"):
            st.markdown(prompt)

        # Call backend
        data = {
            "user_id": user_id,
            "question": prompt
        }

        with st.spinner("Thinking..."):
            r = requests.post(f"{BACKEND_URL}/ask", data=data)

        if r.status_code == 200:
            answer = r.json()["answer"]

            # Add assistant reply to history
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": answer
            })

            with st.chat_message("assistant"):
                st.markdown(answer)
        else:
            st.error(r.text)
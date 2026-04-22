import os
import streamlit as st
from middleware import answer_business_or_general


st.set_page_config(page_title="Business Q&A Bot", page_icon="💬", layout="centered")

st.title("Business Q&A Bot")
st.caption("Ask business transaction questions or general questions.")

qa_file = os.path.join(os.path.dirname(__file__), "business_qa.csv")

if "messages" not in st.session_state:
    st.session_state.messages = []

if not os.path.exists(qa_file):
    st.error("Knowledge base file not found: business_qa.csv")
    st.stop()

with st.sidebar:
    st.subheader("Settings")
    use_llm_enrichment = st.toggle(
        "LLM Enriched Answers",
        value=False,
        help="OFF: Returns exact mapped transaction answer (fast, free).\nON: Passes matched answer to GPT for a richer conversational response (slower, uses API)."
    )
    st.divider()
    st.subheader("Knowledge Base")
    st.write("Source file:")
    st.code("business_qa.csv")
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

if use_llm_enrichment:
    st.info("LLM Enriched mode ON — GPT will generate a conversational answer based on the matched transaction.")
else:
    st.info("Direct Mapping mode — Returns exact answer from knowledge base.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

user_question = st.chat_input("Type your question...")
if user_question:
    st.session_state.messages.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.write(user_question)

    with st.spinner("Thinking..."):
        try:
            answer = answer_business_or_general(
                user_question=user_question,
                qa_file_path=qa_file,
                use_llm_enrichment=use_llm_enrichment
            )
        except Exception as exc:
            answer = f"Error: {exc}"

    st.session_state.messages.append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.write(answer)

import streamlit as st
from src.retrieval import retrieve
from src.generation import generate_stream

st.set_page_config(
    page_title="企业知识库助手",
    page_icon="🏢",
    layout="centered"
)

st.title("🏢 企业知识库智能问答")
st.caption("基于 RAG 架构的企业知识问答系统")

if "messages" not in st.session_state:
    st.session_state.messages = []

if st.button("清空对话"):
    st.session_state.messages = []
    st.rerun()

# 展示历史对话
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "sources" in msg and msg["sources"]:
            with st.expander("📄 查看来源"):
                shown = set()
                for src in msg["sources"]:
                    key = (
                        src.get("source", ""),
                        src.get("section_title", ""),
                        src.get("page_start")
                    )
                    if key in shown:
                        continue
                    shown.add(key)

                    page = src.get("page_start")
                    page_info = f" · 第{page}页" if page is not None else ""
                    st.markdown(
                        f"**{src.get('source', '')}** · "
                        f"{src.get('section_title', '')}"
                        f"{page_info}"
                    )

query = st.chat_input("请输入你的问题，例如：员工请假需要什么流程？")

if query:
    st.session_state.messages.append({"role": "user", "content": query})

    with st.chat_message("user"):
        st.markdown(query)

    try:
        with st.spinner("检索中..."):
            docs = retrieve(query)
    except Exception as e:
        st.error(f"检索失败：{e}")
        st.stop()

    with st.chat_message("assistant"):
        answer_placeholder = st.empty()
        full_answer = ""

        try:
            if not docs:
                full_answer = "未检索到相关文档内容，请换个问法试试。"
                answer_placeholder.markdown(full_answer)
            else:
                for chunk in generate_stream(query, docs):
                    full_answer += chunk
                    answer_placeholder.markdown(full_answer + "▌")
                answer_placeholder.markdown(full_answer)
        except Exception as e:
            full_answer = f"生成回答时出错：{e}"
            answer_placeholder.markdown(full_answer)

        if docs:
            with st.expander("📄 查看来源"):
                shown = set()
                for doc in docs:
                    key = (
                        doc.get("source", ""),
                        doc.get("section_title", ""),
                        doc.get("page_start")
                    )
                    if key in shown:
                        continue
                    shown.add(key)

                    page = doc.get("page_start")
                    page_info = f" · 第{page}页" if page is not None else ""
                    st.markdown(
                        f"**{doc.get('source', '')}** · "
                        f"{doc.get('section_title', '')}"
                        f"{page_info}"
                    )

    st.session_state.messages.append({
        "role": "assistant",
        "content": full_answer,
        "sources": docs
    })
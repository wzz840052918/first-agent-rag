import requests
import streamlit as st
import os
API_BASE = os.getenv("API_BASE", "http://127.0.0.1:8000")

st.set_page_config(page_title="问答助手", page_icon="🤖")
st.title("🤖 企业知识库问答 Agent")

with st.sidebar:
    st.header("设置")
    thread_id = st.text_input("会话ID", "default")
    st.header("上传文档")
    uploaded = st.file_uploader("选择txt/md文件", type=["txt", "md"])

    if uploaded and st.button("上传"):
        with st.spinner("切分、向量化、入库中..."):
            resp = requests.post(
                f"{API}/upload",
                files={"file": (uploaded.name, uploaded.getvalue())},
                timeout=180
            )
        if resp.ok:
            data = resp.json()
            st.success(f"{data['filename']} 入库完成：{data['inserted']}块")
        else:
            st.error(f"上传失败：{resp.status_code} {resp.text}")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg['role']):
        st.markdown(msg['content'])

if prompt := st.chat_input("问点什么？。。。"):
    st.session_state.messages.append(
        {"role":"user", "content": prompt}
    )
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("雷霆大思考中..."):
            resp = requests.post(
                f"{API}/chat",
                json={"message": prompt, "thread_id": thread_id},
                timeout=180
            )
        answer = resp.json()['answer'] if resp.ok else f"请求失败，{resp.status_code} {resp.text}"
        st.markdown(answer)
    st.session_state.messages.append(
        {"role":"assistant", "content": answer}
    )
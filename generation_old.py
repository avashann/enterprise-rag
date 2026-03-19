import os
from typing import List, Dict
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
MODEL = "deepseek-chat"

client = OpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url=DEEPSEEK_BASE_URL
)

SYSTEM_PROMPT = """你是一个企业内部知识库助手。
你的任务是根据提供的文档内容回答员工的问题。

规则：
1. 只基于提供的文档内容回答，不要使用你自己的知识
2. 如果文档里没有相关信息，直接说"文档中未找到相关信息"
3. 回答要简洁清晰，直接回答问题
4. 回答结尾注明信息来源（文档名+章节）
"""

def build_context(retrieved_docs: List[Dict]) -> str:
    """把检索到的文档拼成context送给LLM"""
    context_parts = []
    for i, doc in enumerate(retrieved_docs, 1):
        source = doc.get("source", "未知来源")
        section = doc.get("section_title", "")
        page = doc.get("page_start")
        page_info = f"第{page}页" if page else ""
        content = doc.get("parent_content", doc.get("text", ""))

        context_parts.append(
            f"[文档{i}] 来源：{source} | 章节：{section} {page_info}\n{content}"
        )

    return "\n\n---\n\n".join(context_parts)


def generate(query: str, retrieved_docs: List[Dict]) -> str:
    """非流式生成，用于测试"""
    context = build_context(retrieved_docs)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"以下是相关文档内容：\n\n{context}\n\n问题：{query}"
        }
    ]

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.1,  # 低temperature，减少幻觉
        max_tokens=1000
    )

    return response.choices[0].message.content


def generate_stream(query: str, retrieved_docs: List[Dict]):
    """流式生成，用于Streamlit界面"""
    context = build_context(retrieved_docs)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"以下是相关文档内容：\n\n{context}\n\n问题：{query}"
        }
    ]

    stream = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.1,
        max_tokens=1000,
        stream=True
    )

    for chunk in stream:
        delta = chunk.choices[0].delta
        if delta.content:
            yield delta.content


if __name__ == "__main__":
    # 快速测试
    from retrieval import retrieve

    query = "员工请假需要什么流程"
    print(f"问题：{query}\n")

    docs = retrieve(query)
    answer = generate(query, docs)

    print(f"回答：\n{answer}")
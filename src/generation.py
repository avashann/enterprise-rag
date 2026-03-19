import os
from typing import List, Dict, Generator

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
MODEL = os.getenv("GENERATION_MODEL", "deepseek-chat")

# generation 层控制参数
MAX_CONTEXT_DOCS = 3              # 最多带几个检索结果进生成
MAX_CHARS_PER_DOC = 1200          # 每个文档最多带多少字符
TEMPERATURE = 0.1
MAX_TOKENS = 1000

if not DEEPSEEK_API_KEY:
    raise ValueError("缺少 DEEPSEEK_API_KEY，请在 .env 中配置")

client = OpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url=DEEPSEEK_BASE_URL
)

SYSTEM_PROMPT = """你是企业内部知识库问答助手。

你只能基于给定的文档上下文回答问题，禁止使用任何外部知识、常识或猜测补全答案。

回答规则：
1. 只能依据提供的上下文回答。
2. 如果上下文不足以支持答案，必须只回答：文档中未找到相关信息
3. 不要编造流程、规则、时间、责任人、例外情况等信息。
4. 回答要简洁、专业、直接，优先回答结论，再补充必要细节。
5. 如果能够回答，回答末尾必须单独输出一行“来源：”并列出引用的文档名、章节、页码。
6. 如果多个文档内容一致或互补，可以合并表述，但不要重复。
"""

USER_PROMPT_TEMPLATE = """请严格基于下面提供的文档上下文回答问题。

要求：
- 只能依据上下文回答
- 若上下文证据不足，直接回答：文档中未找到相关信息
- 不要使用任何外部知识
- 回答末尾输出来源

上下文：
{context}

问题：
{query}
"""


def _safe_str(value) -> str:
    return "" if value is None else str(value)


def _format_source_line(doc: Dict) -> str:
    source = _safe_str(doc.get("source", "未知来源"))
    section = _safe_str(doc.get("section_title", "")).strip()
    page = doc.get("page_start")

    parts = [source]
    if section:
        parts.append(f"章节：{section}")
    if page is not None:
        parts.append(f"页码：第{page}页")

    return " | ".join(parts)


def _truncate_text(text: str, max_chars: int) -> str:
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "..."


def build_context(
    retrieved_docs: List[Dict],
    max_docs: int = MAX_CONTEXT_DOCS,
    max_chars_per_doc: int = MAX_CHARS_PER_DOC
) -> str:
    """
    把检索结果组织成更稳定、更紧凑的上下文：
    1. 去重
    2. 限制文档数
    3. 限制每段长度
    """
    if not retrieved_docs:
        return ""

    context_parts = []
    seen = set()
    doc_idx = 1

    for doc in retrieved_docs:
        if len(context_parts) >= max_docs:
            break

        source = _safe_str(doc.get("source", "未知来源"))
        section = _safe_str(doc.get("section_title", ""))
        page = doc.get("page_start")
        content = _safe_str(doc.get("parent_content", doc.get("text", ""))).strip()

        # 去重，避免相同 parent 或几乎相同内容重复进入 prompt
        dedup_key = (
            _safe_str(doc.get("parent_id", "")),
            source,
            section,
            page,
            content[:120],
        )
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        if not content:
            continue

        source_line = _format_source_line(doc)
        content = _truncate_text(content, max_chars_per_doc)

        context_parts.append(
            f"[文档{doc_idx}]\n"
            f"来源：{source_line}\n"
            f"内容：\n{content}"
        )
        doc_idx += 1

    return "\n\n---\n\n".join(context_parts)


def _build_messages(query: str, retrieved_docs: List[Dict]) -> List[Dict]:
    context = build_context(retrieved_docs)

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": USER_PROMPT_TEMPLATE.format(
                context=context,
                query=query
            )
        }
    ]


def _fallback_no_info() -> str:
    return "文档中未找到相关信息"


def generate(query: str, retrieved_docs: List[Dict]) -> str:
    """
    非流式生成
    """
    if not retrieved_docs:
        return _fallback_no_info()

    messages = _build_messages(query, retrieved_docs)

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS
        )
        answer = response.choices[0].message.content
        return answer.strip() if answer else _fallback_no_info()
    except Exception as e:
        return f"生成失败：{e}"


def generate_stream(query: str, retrieved_docs: List[Dict]) -> Generator[str, None, None]:
    """
    流式生成
    """
    if not retrieved_docs:
        yield _fallback_no_info()
        return

    messages = _build_messages(query, retrieved_docs)

    try:
        stream = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=True
        )

        has_output = False
        for chunk in stream:
            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta
            content = getattr(delta, "content", None)
            if content:
                has_output = True
                yield content

        if not has_output:
            yield _fallback_no_info()

    except Exception as e:
        yield f"生成失败：{e}"


if __name__ == "__main__":
    from retrieval import retrieve

    query = "员工请假需要什么流程"
    print(f"问题：{query}\n")

    docs = retrieve(query)
    print(f"检索到 {len(docs)} 条结果\n")

    answer = generate(query, docs)
    print("回答：")
    print(answer)
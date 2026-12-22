import re

from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from app.core.milvus_client import get_milvus_client

from app.core.config import settings
from app.core.models import get_llm, get_embeddings

collection_name = 'knowledge_base'


@tool
def knowledge_search(query: str) -> str:
    """
    知识库检索工具
    """
    question_vector = get_embeddings().embed_query(query)
    client = get_milvus_client()
    hits = client.search(
        collection_name=collection_name,
        data=[question_vector],
        limit=4,
        output_fields=['text', 'source', 'chunk_index'],
    )[0]
    parts = []
    for hit in hits:
        if hit["distance"] < settings.milvus_threshold:
            continue
        e = hit["entity"]
        parts.append(f"[{e['source']} 块{e['chunk_index']} 相似度{hit['distance']:.3f}]\n{e['text']}")
    return "\n\n".join(parts) if parts else "知识库中没有检索到相关内容。"



@tool
def caculator(expression: str) -> str:
    """
    计算数学表达式
    """
    if not re.fullmatch(r"[\d\.\+\-\*/\(\) ]+", expression):
        return "表达式包含非法字符。"

    return str(eval(expression, {"__builtins__": {}}, {}))


tools = [knowledge_search, caculator]
tool_map = {tool.name: tool for tool in tools}

SYSTEM = """你是一个智能助手，可以使用工具。

- 涉及文档知识的问题，先用 knowledge_search 检索，只依据检索结果回答并标明出处；检索不到就如实说不知道。

- 涉及算术的问题，用 calculator 计算，不要心算。

- 闲聊或常识问题直接回答，不要调用工具。
"""


def run_agent(question: str, max_steps: int = 5) -> str:
    llm = get_llm().bind_tools(tools)
    messages = [
        SystemMessage(SYSTEM),
        HumanMessage(question)
    ]

    for step in range(1, max_steps + 1):
        response = llm.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            # 没有调用任何工具，直接给出最终结果
            print(f"第{step}轮直接回答")
            return response.content

        for call in response.tool_calls:
            print(f"[第{step}步] 调用工具 {call['name']}，参数 {call['args']}")
            result = tool_map[call['name']].invoke(call['args'])
            print(f"    工具返回{str(result)[:120]}...")
            messages.append(ToolMessage(content=result, tool_call_id=call['id']))

    return "达到最大步数，未能回答"


if __name__ == '__main__':
    import sys

    print(run_agent(sys.argv[1] if len(sys.argv) > 1 else "你好"))

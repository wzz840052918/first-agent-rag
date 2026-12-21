from langchain_core.messages import SystemMessage, HumanMessage, \
    ToolMessage  # 导入消息类型：SystemMessage 是系统提示，HumanMessage 是用户提问
from langgraph.graph import MessagesState, StateGraph, START  # 导入消息状态、状态图构建器和起始节点常量
from langgraph.prebuilt import ToolNode, tools_condition  # 导入工具节点和判断是否调用工具的条件函数

from app.core.models import get_llm  # 导入获取大语言模型实例的函数
from app.agent.react_agent import tools, SYSTEM  # 导入已有的工具列表和系统提示词

llm_with_tools = get_llm().bind_tools(tools)  # 获取模型并绑定工具，让模型知道可以调用哪些工具
MAX_HISTORY = 20 # 喂给模型的历史上限，防止上下文无限膨胀

def _trim(messages):
    """只保留最近MAX_HISTORY条；开头若是孤儿ToolMessage 就丢掉，否则模型API会因为tool_call对不上而报错"""
    trimmed = messages[-MAX_HISTORY:]
    while trimmed and isinstance(trimmed[0], ToolMessage):
        trimmed = trimmed[1:]
    return trimmed

def agent_node(state: MessagesState):  # 定义 Agent 节点函数，参数 state 是当前图的状态
    # SYSTEM每轮临时拼在最前面，不存进State中
    # 否则每轮invoke都塞一条， 历史里会堆满重复的系统提示
    prompt = [SystemMessage(SYSTEM)] + _trim(state['messages'])
    return {"messages": [llm_with_tools.invoke(prompt)]}

def build_graph(checkpointer=None):
    builder = StateGraph(MessagesState)  # 创建状态图，使用 MessagesState 作为状态结构
    builder.add_node("agent", agent_node)  # 添加名为 agent 的节点，执行 agent_node 函数
    builder.add_node("tools", ToolNode(tools))  # 添加名为 tools 的节点，自动执行模型请求的工具
    builder.add_edge(START, "agent")  # 添加从起点 START 到 agent 的边，表示流程从 agent 开始
    builder.add_conditional_edges("agent", tools_condition)  # 添加条件边：有工具调用则去 tools，否则结束
    builder.add_edge("tools", "agent")  # 添加从 tools 回到 agent 的边，工具执行完再让模型继续判断
    graph = builder.compile(checkpointer=checkpointer)  # 编译状态图，生成可运行的 graph 对象
    return graph


def run_agent(question: str, thread_id: str = "default") -> str:  # 定义运行函数，输入用户问题，返回最终回答
    graph = build_graph()
    result = graph.invoke(  # 调用图执行并获取结果
        {"messages": [HumanMessage(question)]},  # 构造初始消息：系统提示词加上用户问题
        config={
            "configurable": {"thread_id": thread_id},
            "recursion_limit": 10
        }  # 限制图最多递归 10 次，避免工具调用无限循环
    )
    print(f"[thread={thread_id} 历史消息数={len(result['messages'])}]")
    return result["messages"][-1].content


if __name__ == '__main__':
    import sys
    thread_id = sys.argv[1] if len(sys.argv) > 1 else "default"
    print(f"进入对话（thread={thread_id}），输入 exit 退出，/thread <id> 切换会话")
    while True:
        question = input("你：").strip()
        if not question:
            continue
        if question == "exit":
            break
        if question.startswith("/thread "):
            thread_id = question.split(maxsplit=1)[1]
            print(f"已切换到 thread={thread_id}")
            continue
        print("Agent：", run_agent(question, thread_id))
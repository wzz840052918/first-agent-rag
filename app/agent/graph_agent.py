from langchain_core.messages import SystemMessage, HumanMessage  # 导入消息类型：SystemMessage 是系统提示，HumanMessage 是用户提问
from langgraph.graph import MessagesState, StateGraph, START  # 导入消息状态、状态图构建器和起始节点常量
from langgraph.prebuilt import ToolNode, tools_condition  # 导入工具节点和判断是否调用工具的条件函数

from app.core.models import get_llm  # 导入获取大语言模型实例的函数
from app.agent.react_agent import tools, SYSTEM  # 导入已有的工具列表和系统提示词

llm_with_tools = get_llm().bind_tools(tools)  # 获取模型并绑定工具，让模型知道可以调用哪些工具


def agent_node(state: MessagesState):  # 定义 Agent 节点函数，参数 state 是当前图的状态
    return {"messages": [llm_with_tools.invoke(state["messages"])]}  # 把历史消息交给模型，返回模型的新消息


builder = StateGraph(MessagesState)  # 创建状态图，使用 MessagesState 作为状态结构
builder.add_node("agent", agent_node)  # 添加名为 agent 的节点，执行 agent_node 函数
builder.add_node("tools", ToolNode(tools))  # 添加名为 tools 的节点，自动执行模型请求的工具
builder.add_edge(START, "agent")  # 添加从起点 START 到 agent 的边，表示流程从 agent 开始
builder.add_conditional_edges("agent", tools_condition)  # 添加条件边：有工具调用则去 tools，否则结束
builder.add_edge("tools", "agent")  # 添加从 tools 回到 agent 的边，工具执行完再让模型继续判断
graph = builder.compile()  # 编译状态图，生成可运行的 graph 对象


def run_agent(question: str) -> str:  # 定义运行函数，输入用户问题，返回最终回答
    result = graph.invoke(  # 调用图执行并获取结果
        {"messages": [SystemMessage(SYSTEM), HumanMessage(question)]},  # 构造初始消息：系统提示词加上用户问题
        config={"recursion_limit": 10}  # 限制图最多递归 10 次，避免工具调用无限循环
    )  # invoke 调用结束

    for msg in result["messages"]:  # 遍历执行过程中产生的所有消息
        kind = type(msg).__name__  # 获取消息对象的类名，例如 AIMessage、ToolMessage
        calls = getattr(msg, "tool_calls", None)  # 尝试获取工具调用列表，普通消息通常没有该属性
        if calls:  # 如果这条消息包含工具调用
            print(f"[{kind}] 调用工具: {[(c['name'], c['args']) for c in calls]}")  # 打印工具名称和参数
        elif kind != "SystemMessage":  # 否则如果它不是系统消息
            print(f"[{kind}] {str(msg.content)[:100]}")  # 打印消息内容的前 100 个字符
        return result["messages"][-1].content  # 返回最后一条消息的内容（该行在循环内，会提前返回）

if __name__ == '__main__':
    import sys
    print(run_agent(sys.argv[1] if len(sys.argv) > 1 else "你好"))
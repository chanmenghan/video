"""
LangGraph 入门教程
==================

核心概念：
1. State - 共享状态，整个图运行过程中流转的数据
2. Node - 节点，执行特定任务的函数
3. Edge - 边，连接节点，决定执行流程

特点：
- 基于状态机思维设计 Agent
- 支持条件分支（根据状态决定下一步）
- 支持循环（工具调用）
- 可视化调试
"""

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from typing import TypedDict, Annotated, Literal
from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.tools import tool
import os
from dotenv import load_dotenv
import requests


load_dotenv()



# ============================================================
# 第一部分：定义 State（状态）
# ============================================================

class AgentState(TypedDict):
    """
    Agent 的状态定义

    使用 TypedDict 定义状态的类型结构
    add_messages 用于合并消息列表（新消息追加）
    """
    messages: Annotated[list, add_messages]
    final_answer: str


# ============================================================
# 第二部分：定义工具（Tools）
# ============================================================

@tool
def get_weather_by_city(city: str) -> str:
    """查询指定城市的天气信息，包括未来3天预报。"""
    try:
        city_encoded = requests.utils.quote(city)
        response = requests.get(f"https://wttr.in/{city_encoded}?format=j1", timeout=10)
        if response.status_code == 200:
            data = response.json()
            current = data.get('current_condition', [{}])[0]
            nearest_area = data.get('nearest_area', [{}])[0]
            location = nearest_area.get('areaName', [{}])[0].get('value', city)

            result = f"📍 {location} 天气\n"
            result += f"温度: {current.get('temp_C', 'N/A')}°C\n"
            result += f"天气: {current.get('weatherDesc', [{}])[0].get('value', 'N/A')}\n"
            result += f"风速: {current.get('windspeedKmph', 'N/A')} km/h\n"
            result += f"湿度: {current.get('humidity', 'N/A')}%\n"

            result += "\n📅 未来3天预报:\n"
            for day in data.get('weather', [])[:3]:
                date = day.get('date', 'N/A')
                max_temp = day.get('maxtempC', 'N/A')
                min_temp = day.get('mintempC', 'N/A')
                desc = day.get('hourly', [{}])[0].get('weatherDesc', [{}])[0].get('value', 'N/A')
                result += f"  {date}: {desc}, {min_temp}~{max_temp}°C\n"

            return result
        else:
            return f"获取{city}天气失败"
    except Exception as e:
        return f"获取{city}天气失败: {str(e)}"


@tool
def get_current_time(format: str = "%Y-%m-%d %H:%M:%S") -> str:
    """获取当前本地时间。"""
    from datetime import datetime
    return datetime.now().strftime(format)


TOOLS = [get_weather_by_city, get_current_time]


# ============================================================
# 第三部分：定义 Node（节点）
# ============================================================

def create_llm_node(model_name: str = "deepseek-chat"):
    """创建 LLM 节点工厂函数"""

    llm = ChatDeepSeek(
        model=model_name,
        temperature=0.7,
        api_key=os.getenv("DEEPSEEK_API_KEY")
    ).bind_tools(TOOLS)

    def llm_node(state: AgentState) -> AgentState:
        """
        LLM 节点：调用 LLM 生成回复

        Args:
            state: 当前状态（包含 messages 历史）

        Returns:
            更新后的状态
        """
        messages = state["messages"]

        system_msg = SystemMessage(
            content="你是一个智能助手，可以使用工具查询天气和时间。"
        )

        response = llm.invoke([system_msg] + messages)

        return {
            "messages": [response],
            "final_answer": response.content if not response.tool_calls else ""
        }

    return llm_node


def tool_node(state: AgentState) -> AgentState:
    """
    工具节点：执行 LLM 调用的工具

    从 LLM 的响应中提取 tool_calls，逐一执行，
    然后将结果作为消息追加到历史中。
    """
    last_message = state["messages"][-1]

    if not hasattr(last_message, 'tool_calls') or not last_message.tool_calls:
        return state

    tool_results = []
    for tool_call in last_message.tool_calls:
        tool_name = tool_call.get('name')
        tool_args = tool_call.get('args', {})

        if tool_name == "get_weather_by_city":
            result = get_weather_by_city.invoke(tool_args)
        elif tool_name == "get_current_time":
            result = get_current_time.invoke(tool_args)
        else:
            result = f"未知工具: {tool_name}"

        tool_results.append({
            "role": "tool",
            "content": str(result),
            "tool_call_id": tool_call.get('id', '')
        })

    return {
        "messages": tool_results,
        "final_answer": ""
    }


# ============================================================
# 第四部分：定义 Edge（边）- 路由逻辑
# ============================================================

def should_continue(state: AgentState) -> Literal["llm_node", "__end__"]:
    """
    条件边函数：决定下一步是继续调用 LLM 还是结束

    检查最后一条消息是否有 tool_calls：
    - 有工具调用 → 继续执行工具 → 回到 llm_node
    - 没有工具调用 → 返回最终答案 → 结束
    """
    last_message = state["messages"][-1]

    if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
        return "llm_node"

    return END


# ============================================================
# 第五部分：构建和编译 Graph
# ============================================================

def create_agent_graph(model_name: str = "deepseek-chat") -> StateGraph:
    """
    创建 Agent 图

    流程：
    start → llm_node → should_continue → [工具] → llm_node → ... → end
                        ↓
                      （无工具）→ end
    """

    graph = StateGraph(AgentState)

    llm_node = create_llm_node(model_name)

    graph.add_node("llm_node", llm_node)
    graph.add_node("tool_node", tool_node)

    graph.set_entry_point("llm_node")

    graph.add_conditional_edges(
        "llm_node",
        should_continue,
        {
            "llm_node": "tool_node",
            END: END
        }
    )

    graph.add_edge("tool_node", "llm_node")

    return graph.compile()


# ============================================================
# 第六部分：运行 Agent
# ============================================================

def run_agent(query: str, model_name: str = "deepseek-chat") -> str:
    """运行 Agent 并返回最终答案"""
    graph = create_agent_graph(model_name)

    initial_state = {
        "messages": [HumanMessage(content=query)],
        "final_answer": ""
    }

    final_state = graph.invoke(initial_state)

    return final_state.get("final_answer") or final_state["messages"][-1].content


if __name__ == "__main__":
    print("=" * 50)
    print("🤖 LangGraph 天气查询智能体")
    print("=" * 50)
    print("示例问题:")
    print("  - 北京天气怎么样？")
    print("  - 现在几点了？")
    print("\n输入 'quit' 退出\n")

    graph = create_agent_graph()

    while True:
        query = input("你: ").strip()
        if query.lower() in ["quit", "exit"]:
            break
        if not query:
            continue

        print("\n🔍 思考中...\n")

        initial_state = {
            "messages": [HumanMessage(content=query)],
            "final_answer": ""
        }

        final_state = graph.invoke(initial_state)

        last_msg = final_state["messages"][-1]
        if hasattr(last_msg, 'tool_calls') and last_msg.tool_calls:
            answer = final_state["final_answer"]
        else:
            answer = last_msg.content

        print(f"助手: {answer}\n")
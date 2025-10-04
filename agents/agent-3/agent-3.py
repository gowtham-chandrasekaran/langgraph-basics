# this is a ReAct agent
from langchain_groq import ChatGroq
from typing import TypedDict, Sequence, Annotated
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, BaseMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from dotenv import load_dotenv

load_dotenv()

# Annotated - provides more context wihtout affecting the type itself

class AgentState(TypedDict):
    messages : Annotated[Sequence[BaseMessage],add_messages]

@tool
def add(a: int, b: int):
    """This is an addition function that adds two numbers together"""
    return a+b

@tool
def subtract(a: int, b: int):
    """This is an subtraction function that subtracts two numbers together"""
    return a-b

@tool
def mulitply(a: int, b: int):
    """This is a multiplication function that multiplies two numbers together"""
    return a*b

tools = [add,subtract,mulitply]

# Give access of the tools to the model
model = ChatGroq(model="llama-3.1-8b-instant").bind_tools(tools)

def model_call(state:AgentState)->AgentState:
    system_prompt = SystemMessage(content="You are my AI assistant, please answer my query to the best of your ability")
    response = model.invoke([system_prompt] + state["messages"])
    return {"messages":[response]} # the reducer function add_messages will append the message instead of replacing the state["messages"]

def should_continue(state:AgentState):
    messages = state["messages"]
    last_message = messages[-1]
    if not last_message.tool_calls:
        return "end"
    else:
        return "continue"
    
graph = StateGraph(AgentState)
graph.add_node("our_agent",model_call)
graph.add_edge(START,"our_agent")

tool_node = ToolNode(tools=tools)
graph.add_node("tools",tool_node)

graph.add_conditional_edges(
    "our_agent",
    should_continue,
    {
        "continue":"tools",
        "end":END
    }
)

graph.add_edge("tools","our_agent")
app = graph.compile()


def print_stream(stream):
    for s in stream:
        message = s["messages"][-1]
        if isinstance(message,tuple):
            print(message)
        else:
            message.pretty_print()

inputs = {"messages":[("user","Add 12+10 and then multiply the result by 10. Later take the final result and subtract by 10. What is the result? Also tell me a joke")]}
print_stream(app.stream(inputs,stream_mode="values"))





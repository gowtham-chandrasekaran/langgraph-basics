# this app remembers memory of the chat

from langchain_groq import ChatGroq
from typing import TypedDict, List, Union
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv

load_dotenv()

class AgentState(TypedDict):
    messages : List[Union[HumanMessage,AIMessage]]

llm = ChatGroq(model="llama-3.1-8b-instant")

def process(state:AgentState)->AgentState:
    """This node will solve the request you input"""
    response = llm.invoke(state["messages"])
    state["messages"].append(AIMessage(content=response.content))
    print(f"\n AI: {response.content}")
    return state

graph = StateGraph(AgentState)
graph.add_node("process",process)
graph.add_edge(START,"process")
graph.add_edge("process",END)
agent = graph.compile()

converstation_history = []

user_input = input("Enter: ")
while user_input != "exit":
    converstation_history.append(HumanMessage(content=user_input))
    result = agent.invoke({"messages":converstation_history})
    converstation_history = result["messages"]

    user_input = input("Enter: ")



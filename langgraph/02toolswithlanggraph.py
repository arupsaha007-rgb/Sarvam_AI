# Run a model with search and notification tools; no checkpointer persists this run.

from typing import Annotated
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
from IPython.display import Image, display
import gradio as gr
from langgraph.prebuilt import ToolNode, tools_condition
import requests
import os
from langchain_openai import ChatOpenAI
from typing import TypedDict
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_sarvam import ChatSarvam

# Our favorite first step! Crew was doing this for us, by the way.
# Load API credentials and settings from .env before constructing clients.
load_dotenv(override=True)

serper = GoogleSerperAPIWrapper()
# print(serper.run("What is the capital of France?"))

from langchain_core.tools import Tool

tool_search =Tool(
        name="search",
        func=serper.run,
        description="Useful for when you need more information from an online search"
    )

# print(tool_search.invoke("What is the capital of France?"))

pushover_token = os.getenv("PUSHOVER_TOKEN")
pushover_user = os.getenv("PUSHOVER_USER")
pushover_url = "https://api.pushover.net/1/messages.json"

# Send a real Pushover request using credentials loaded from the environment.
def push(text: str):
    """Send a push notification to the user"""
    print(f"Pushing message::{str}")
    requests.post(pushover_url, data = {"token": pushover_token, "user": pushover_user, "message": text})

tool_push = Tool(
        name="send_push_notification",
        func=push,
        description="useful for when you want to send a push notification"
    )

# tool_push.invoke("Hello, me")

tools = [tool_search, tool_push]

# Step 1: Define the State object
# The reducer merges new messages into history and updates existing messages by ID.
class State(TypedDict):
    messages: Annotated[list, add_messages]

# Step 2: Start the Graph Builder with this State class
# Create the graph builder with the schema used to merge node updates.
graph_builder = StateGraph(State)


# This is different:
# llm = ChatSarvam(model="sarvam-105b")
llm = ChatOpenAI(model="gpt-5-nano")
# Binding supplies tool schemas to the model; ToolNode executes any requested calls.
llm_with_tools = llm.bind_tools(tools)

# Step 3: Create a Node


# The model may return a final answer or tool calls for the tools node to execute.
def chatbotnode(state: State):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}

graph_builder.add_node("chatbot", chatbotnode)
graph_builder.add_node("tools", ToolNode(tools=tools))

# Step 4: Create Edges


# Inspect the latest reply for tool calls; this example supplies tools as the route destination.
graph_builder.add_conditional_edges( "chatbot", tools_condition, "tools")

# Any time a tool is called, we return to the chatbot to decide the next step
graph_builder.add_edge("tools", "chatbot")
graph_builder.add_edge(START, "chatbot")

# Step 5: Compile the Graph
# Compile the node and edge definitions into an executable graph without persistent checkpoints.
graph = graph_builder.compile()
# display(Image(graph.get_graph().draw_mermaid_png()))
print(graph.get_graph().print_ascii())
# user_input = "How is the weather of Bangalore today? Use the tools to find out. Once you get the weather details push notifications"
user_input = "Explain LangGraph. Only answer with 5 lines."
print(f"User Input::{user_input}")
print("-------------------------------------------------------------------------------------------")
print(graph.invoke({"messages": [{"role": "user", "content": user_input}]}))



# Build a one-node graph that returns a random reply, then expose it through Gradio.

from typing import Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
from IPython.display import Image, display
import gradio as gr
from langchain_openai import ChatOpenAI
from pydantic import BaseModel
import random

print('Hello!!')

# Some useful constants

nouns = ["Cabbages", "Unicorns", "Toasters", "Penguins", "Bananas", "Zombies", "Rainbows", "Eels", "Pickles", "Muffins"]
adjectives = ["outrageous", "smelly", "pedantic", "existential", "moody", "sparkly", "untrustworthy", "sarcastic", "squishy", "haunted"]

# Our favorite first step! Crew was doing this for us, by the way.
# Load API credentials and settings from .env before constructing clients.
load_dotenv(override=True)


# Annotated can carry descriptive metadata; this function simply demonstrates a typed callable.
def shout(text: Annotated[str, "something to be shouted"]) -> str:
    print(text.upper())
    return text.upper()

shout("hello")

# The reducer merges new messages into history and updates existing messages by ID.
class State(BaseModel):
     messages: Annotated[list, add_messages]

# Create the graph builder with the schema used to merge node updates.
graph_builder = StateGraph(State)



# Return only the new assistant message; the state reducer merges it with the incoming message.
def our_first_node(old_state: State) -> State:

    reply = f"{random.choice(nouns)} are {random.choice(adjectives)}"
    messages = [{"role": "assistant", "content": reply}]

    new_state = State(messages=messages)

    return new_state

graph_builder.add_node("first_node", our_first_node)


graph_builder.add_edge(START, "first_node")
graph_builder.add_edge("first_node", END)

# Compile the node and edge definitions into an executable graph without persistent checkpoints.
graph = graph_builder.compile()

# display(Image(graph.get_graph().draw_mermaid_png()))
print(graph.get_graph().print_ascii())

# Convert Gradio input into graph state and return the final reply; UI history is unused here.
def chat(user_input: str, history):
    message = {"role": "user", "content": user_input}
    messages = [message]
    state = State(messages=messages)
    result = graph.invoke(state)
    print(result)
    return result["messages"][-1].content


# Start the interactive Gradio interface; running this statement launches the web server.
gr.ChatInterface(chat).launch()


# Accumulate conversation turns with the add_messages reducer while looping through questions.

from langgraph.graph import START, END, StateGraph, add_messages
from typing_extensions import TypedDict
# from langchain_openai.chat_models import ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage, BaseMessage
from collections.abc import Sequence
from typing import Literal, Annotated
from langchain_sarvam import ChatSarvam


from dotenv import load_dotenv
# Our favorite first step! Crew was doing this for us, by the way.
# Load API credentials and settings from .env before constructing clients.
load_dotenv(override=True)

# Demonstrate how add_messages combines message lists before using the reducer in a graph.
my_list = add_messages([HumanMessage("Hi! I'm Arup."), 
                        AIMessage("Hey, Arup. How can I assist you?")],
                       [HumanMessage("Could you summarize today's news?")])

print(my_list)

# The reducer merges new messages into history and updates existing messages by ID.
class State(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

chat = ChatSarvam(model="sarvam-105b" ,
                  temperature = 0, 
                  max_completion_tokens = 100)

# Read a question from the terminal and return the new conversation messages.
def ask_question(state: State) -> State:
    
    print(f"\n-------> ENTERING ask_question:")
    for i in state["messages"]:
        i.pretty_print()
    
    question = "What is your question?"
    print(question)
    
    return State(messages = [AIMessage(question), HumanMessage(input())])

# Return only the new reply; add_messages merges it with the accumulated conversation.
def chatbot(state: State) -> State:
    
    print(f"\n-------> ENTERING chatbot:")
    for i in state["messages"]:
        i.pretty_print()
    
    response = chat.invoke(state["messages"])
    response.pretty_print()
    
    return State(messages = [response])

# Record the continuation answer so the routing function can choose the next node.
def ask_another_question(state: State) -> State:
    
    print(f"\n-------> ENTERING ask_another_question:")
    for i in state["messages"]:
        i.pretty_print()
    
    question = "Would you like to ask one more question (yes/no)?"
    print(question)
    
    return State(messages = [AIMessage(question), HumanMessage(input())])

# Only the exact answer yes follows the continuation branch; other input ends the graph.
def routing_function(state: State) -> Literal["ask_question", "__end__"]:
    
    if state["messages"][-1].content == "yes":
        return "ask_question"
    else:
        return "__end__"

# Create the graph builder with the schema used to merge node updates.
graph = StateGraph(State)

graph.add_node("ask_question", ask_question)
graph.add_node("chatbot", chatbot)
graph.add_node("ask_another_question", ask_another_question)

graph.add_edge(START, "ask_question")
graph.add_edge("ask_question", "chatbot")
graph.add_edge("chatbot", "ask_another_question")
# Use the routing function result as the name of the next node or the end marker.
graph.add_conditional_edges(source = "ask_another_question", 
                            path = routing_function)

# Compile the node and edge definitions into an executable graph without persistent checkpoints.
graph_compiled = graph.compile()

print(graph_compiled.get_graph().draw_ascii())

graph_compiled.invoke(State(messages = []))

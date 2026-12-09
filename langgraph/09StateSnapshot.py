# Inspect checkpoint snapshots after running conversations on two independent threads.

from langgraph.graph import StateGraph, START, END, MessagesState
from langchain_openai.chat_models import ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, RemoveMessage
from typing import Literal
from langgraph.checkpoint.memory import InMemorySaver

from langchain_sarvam import ChatSarvam


from dotenv import load_dotenv
# Our favorite first step! Crew was doing this for us, by the way.
# Load API credentials and settings from .env before constructing clients.
load_dotenv(override=True)

# MessagesState merges message updates; summary is a separate field replaced on each update.
class State(MessagesState):
    summary: str

# Demonstrate reading a missing summary with an empty-string default before the first turn.
test_state = State()

print(test_state.get("summary", ""))
print(bool(test_state.get("summary", "")))

# chat = ChatSarvam(model="sarvam-105b" ,
#                   temperature = 0, 
#                   max_completion_tokens = 100)

# chat = ChatOpenAI(model = "gpt-4o-mini", 
#                   seed = 365, 
#                   temperature = 0, 
#                   max_completion_tokens = 100)

from langchain_ollama import ChatOllama

# 1. Initialize the local Ollama chat model
# By default, it connects to http://localhost:11434
chat = ChatOllama(
    model="qwen3:1.7b",
    temperature=0.7
)

# Read a question from the terminal and return the new conversation messages.
def ask_question(state: MessagesState) -> MessagesState:
    
    print(f"\n-------> ENTERING ask_question:")
    for i in state["messages"]:
        i.pretty_print()
    
    question = "What is your question?"
    print(question)
    
    return MessagesState(messages = [AIMessage(question), HumanMessage(input())])

# Prepend the saved summary to the remaining messages so the model retains earlier context.
def chatbot(state: State) -> State:
    
    print(f"\n-------> ENTERING chatbot:")
    for i in state["messages"]:
        i.pretty_print()

    print(f"Summary :::::::: {state.get("summary", "")}")
    system_message = f'''
    Here's a quick summary of what's been discussed so far:
    {state.get("summary", "")}
    
    Keep this in mind as you answer the next question.
    '''
    
    response = chat.invoke([SystemMessage(system_message)] + state["messages"])
    response.pretty_print()
    
    return State(messages = [response])



# def ask_another_question(state: State) -> State:
    
#     print(f"\n-------> ENTERING ask_another_question:")
    
#     question = "Would you like to ask one more question (yes/no)?"
#     print(question)
    
#     return State(messages = [AIMessage(question), HumanMessage(input())])


# Merge the current conversation into the running summary, then remove the original messages.
def summarize_and_delete_messages(state: State) -> State:
    print(f"\n-------> ENTERING summarize_and_delete_messages:")
    
    new_conversation = ""
    for i in state["messages"]:
        new_conversation += f"{i.type}: {i.content}\n\n"
        
    summary_instructions = f'''
Update the ongoing summary by incorporating the new lines of conversation below.  
Build upon the previous summary rather than repeating it so that the result  
reflects the most recent context and developments.


Previous Summary:
{state.get("summary", "")}

New Conversation:
{new_conversation}
'''
    
    print(summary_instructions)
    
    summary = chat.invoke([HumanMessage(summary_instructions)])
    
    # Delete all current messages by ID after saving their content in the summary.
    remove_messages = [RemoveMessage(id = i.id) for i in state["messages"][:]]
    
    return State(messages = remove_messages, summary = summary.content)

# def routing_function(state: State) -> Literal["summarize_and_delete_messages", "__end__"]:
    
#     if state["messages"][-1].content == "yes":
#         return "summarize_and_delete_messages"
#     else:
#         return "__end__"



# Create the graph builder with the schema used to merge node updates.
graph = StateGraph(State)

graph.add_node("ask_question", ask_question)
graph.add_node("chatbot", chatbot)
# graph.add_node("ask_another_question", ask_another_question)
graph.add_node("summarize_and_delete_messages", summarize_and_delete_messages)

graph.add_edge(START, "ask_question")
graph.add_edge("ask_question", "chatbot")
graph.add_edge("chatbot", "summarize_and_delete_messages")
graph.add_edge("summarize_and_delete_messages", END)

# graph_compiled = graph.compile()


# graph_compiled.invoke(State(messages = []))

# Checkpoints live in this Python process and are lost when it exits.
checkpointer = InMemorySaver()
# Compile with the checkpointer so later invocations can restore thread state.
graph_compiled = graph.compile(checkpointer)

print(graph_compiled.get_graph().draw_ascii())
# Reusing this thread ID resumes its saved state; a different ID selects a separate conversation.
config1 = {"configurable": {"thread_id": "1"}}
# Reusing this thread ID resumes its saved state; a different ID selects a separate conversation.
config2 = {"configurable": {"thread_id": "2"}}
graph_compiled.invoke(State(), config1)

print("-------------------------------------------------------------------------------")
print("Again!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
print("-------------------------------------------------------------------------------")

graph_compiled.invoke(State(), config1)

print("-------------------------------------------------------------------------------")
print("Again with separate Thread id!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
print("-------------------------------------------------------------------------------")

graph_compiled.invoke(State(), config2)

# 
print("-------------------------------------------------------------------------------")
print("State Snapshot!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
print("-------------------------------------------------------------------------------")
# Checkpoint history is returned newest first and includes state values and execution metadata.
graph_states = [i for i in graph_compiled.get_state_history(config1)]

print(f"graph_states ::: {graph_states}")


# Reverse the snapshot list to display the conversation from the earliest checkpoint onward.
for i in graph_states[::-1]:
    print(f'''
Messages: {i.values["messages"]}
Summary: {i.values.get("summary", "")}
Next: {i.next}
Step: {i.metadata["step"]}''')












# Replace completed conversation turns with a running summary before the next question.

from langgraph.graph import StateGraph, START, END, MessagesState
from langchain_openai.chat_models import ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, RemoveMessage
from typing import Literal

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

chat = ChatSarvam(model="sarvam-105b" ,
                  temperature = 0, 
                  max_completion_tokens = 100)

# chat = ChatOpenAI(model="gpt-5-nano",
#                   temperature = 0, 
#                   max_completion_tokens = 100)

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



# Record the continuation answer so the routing function can choose the next node.
def ask_another_question(state: State) -> State:
    
    print(f"\n-------> ENTERING ask_another_question:")
    
    question = "Would you like to ask one more question (yes/no)?"
    print(question)
    
    return State(messages = [AIMessage(question), HumanMessage(input())])


# Merge the current conversation into the running summary, then remove the original messages.
def summarize_and_delete_messages(state: State) -> State:
    print(f"\n-------> ENTERING summarize_and_delete_messages:")
    
    new_conversation = ""
    for i in state["messages"]:
        new_conversation += f"{i.type}: {i.content}\n\n"
    print(f"new_conversation::::{new_conversation}")  
    summary_instructions = f'''
Update the ongoing summary by incorporating the new lines of conversation below.  
Build upon the previous summary rather than repeating it so that the result  
reflects the most recent context and developments.


Previous Summary:
{state.get("summary", "")}

New Conversation:
{new_conversation}
'''
    print("summary_instructions::::::::::::::::::::::::")
    print(summary_instructions)
    
    summary = chat.invoke([HumanMessage(summary_instructions)])
    print("summary:::::::::::::::::::::::::::::::::::::::::::::::")
    print(summary)
    # Delete all current messages by ID after saving their content in the summary.
    remove_messages = [RemoveMessage(id = i.id) for i in state["messages"][:]]
    
    return State(messages = remove_messages, summary = summary.content)

# Only the exact answer yes follows the continuation branch; other input ends the graph.
def routing_function(state: State) -> Literal["summarize_and_delete_messages", "__end__"]:
    print(f"Inside routing_function....................{state["messages"][-1].content}")
    if state["messages"][-1].content == "yes":
        return "summarize_and_delete_messages"
    else:
        return "__end__"



# Create the graph builder with the schema used to merge node updates.
graph = StateGraph(State)

graph.add_node("ask_question", ask_question)
graph.add_node("chatbot", chatbot)
graph.add_node("ask_another_question", ask_another_question)
graph.add_node("summarize_and_delete_messages", summarize_and_delete_messages)

graph.add_edge(START, "ask_question")
graph.add_edge("ask_question", "chatbot")
graph.add_edge("chatbot", "ask_another_question")
# Use the routing function result as the name of the next node or the end marker.
graph.add_conditional_edges(source = "ask_another_question", 
                            path = routing_function)
graph.add_edge("summarize_and_delete_messages", "ask_question")

# Compile the node and edge definitions into an executable graph without persistent checkpoints.
graph_compiled = graph.compile()
print(graph_compiled.get_graph().draw_ascii())

graph_compiled.invoke(State(messages = []))














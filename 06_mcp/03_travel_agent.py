from dotenv import load_dotenv
import sys
import asyncio
from pathlib import Path
from langchain.agents import create_agent

# Load local configuration from .env before starting the MCP client.
load_dotenv()


from langchain_mcp_adapters.client import MultiServerMCPClient

async def main():
    from langchain_mcp_adapters.client import MultiServerMCPClient

    client = MultiServerMCPClient(
    {
        "travel_server": {
                "transport": "streamable_http",
                "url": "https://mcp.kiwi.com"
            }
    }
    )

    tools = await client.get_tools()

    from langchain.agents import create_agent
    from langgraph.checkpoint.memory import InMemorySaver

    agent = create_agent(
        "gpt-5-nano",
        tools=tools,
        checkpointer=InMemorySaver(),
        system_prompt="You are a travel agent. No follow up questions."
    )

    from langchain.messages import HumanMessage

    question = HumanMessage(content="Get me a direct flight from San Francisco to Tokyo on March 31st 2027?")
    print(question)
    config = {"configurable": {"thread_id": "1"}}
    response = await agent.ainvoke(
        {"messages": [question]},
        config = config
    )
    
    

    from pprint import pprint
    print("Response ::::::::::::::::::::::::::::::::::::::::::::::::::")
    pprint(response)
    print("Final Response ::::::::::::::::::::::::::::::::::::::::::::::::::")
    print(response['messages'][-1].content)

if __name__ == "__main__":
    # Create the event loop for the async MCP calls when this file is run directly.
    asyncio.run(main())

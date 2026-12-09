from dotenv import load_dotenv
import sys
import asyncio
from pathlib import Path
from langchain.agents import create_agent

# Load local configuration from .env before starting the MCP client.
load_dotenv()


from langchain_mcp_adapters.client import MultiServerMCPClient

async def main():
    client = MultiServerMCPClient(
    {
        "time": {
            "transport": "stdio",
            "command": "uvx",
            "args": [
                "mcp-server-time",
                "--local-timezone=America/New_York"
            ]
        }
    }
)

    tools = await client.get_tools()

    from langchain.agents import create_agent

    agent = create_agent(
        model="gpt-5-nano" ,
        tools=tools,
    )

    from langchain.messages import HumanMessage

    question = HumanMessage(content="What time is it in India?")

    response = await agent.ainvoke(
        {"messages": [question]}
    )

    

    from pprint import pprint
    print("Response ::::::::::::::::::::::::::::::::::::::::::::::::::")
    pprint(response)
    print("Final Response ::::::::::::::::::::::::::::::::::::::::::::::::::")
    print(response['messages'][-1].content)

if __name__ == "__main__":
    # Create the event loop for the async MCP calls when this file is run directly.
    asyncio.run(main())

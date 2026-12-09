from dotenv import load_dotenv
import sys
import asyncio
from pathlib import Path
from langchain.agents import create_agent

# Load local configuration from .env before starting the MCP client.
load_dotenv()


from langchain_mcp_adapters.client import MultiServerMCPClient

async def main():
    # Resolve the server script relative to this file so the launch works from any directory.
    server_path = Path(__file__).resolve().parent / "resources" / "2.1_mcp_server.py"
    # Start the server with the client's Python interpreter and communicate over stdio.
    client = MultiServerMCPClient(
        {
            "local_server": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [str(server_path)],
            }
        }
    )

    # Discover tools from all configured servers and adapt them for LangChain.
    tools = await client.get_tools()

    # Read the resources exposed by the local server, including the GitHub README.
    resources = await client.get_resources("local_server")

    # Fetch the named prompt and extract the content of its first message.
    prompt = await client.get_prompt("local_server", "prompt")
    prompt = prompt[0].content
    print("Prompt::::::::::::::::::::::::::::::::::::::::::::::::::::::::::")
    print(prompt)
    print("Tools::::::::::::::::::::::::::::::::::::::::::::::::::::::::::")
    print(tools)

    from langchain.agents import create_agent

    agent = create_agent(
        model="gpt-5-nano",
        tools=tools,
        system_prompt=prompt
    )

    from langchain.messages import HumanMessage

    config = {"configurable": {"thread_id": "1"}}

    response = await agent.ainvoke(
        {"messages": [HumanMessage(content="Tell me about the langchain-mcp-adapters library")]},
        config=config
    )

    from pprint import pprint
    print("Response ::::::::::::::::::::::::::::::::::::::::::::::::::")
    pprint(response)
    print("Final Response ::::::::::::::::::::::::::::::::::::::::::::::::::")
    print(response['messages'][-1].content)

if __name__ == "__main__":
    # Create the event loop for the async MCP calls when this file is run directly.
    asyncio.run(main())

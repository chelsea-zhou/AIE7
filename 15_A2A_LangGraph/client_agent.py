"""
Simple LangGraph Agent that makes API calls to the A2A Agent Server.

This demonstrates how to create a client agent that communicates with 
the main agent through the A2A protocol.
"""
import asyncio
import logging
from typing import Any, Dict, List, TypedDict, Annotated
from uuid import uuid4

import httpx
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI

from a2a.client import A2ACardResolver, A2AClient
from a2a.types import (
    AgentCard,
    MessageSendParams,
    SendMessageRequest,
)


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ClientState(TypedDict):
    """State for the client agent that interacts with A2A server."""
    messages: Annotated[List, add_messages]
    a2a_client: Any  # A2AClient instance
    task_context: Dict[str, Any]  # For tracking task/context IDs


async def setup_a2a_client(base_url: str = 'http://localhost:10000') -> A2AClient:
    """Initialize the A2A client for communicating with the agent server."""
    httpx_client = httpx.AsyncClient(timeout=httpx.Timeout(60.0))
    resolver = A2ACardResolver(
        httpx_client=httpx_client,
        base_url=base_url,
    )
    
    # Fetch the agent card
    agent_card = await resolver.get_agent_card()
    logger.info(f"Connected to agent: {agent_card.name}")
    
    # Return the client
    return A2AClient(httpx_client=httpx_client, agent_card=agent_card)


async def call_a2a_agent_node(state: ClientState) -> Dict[str, Any]:
    """
    Node that calls the A2A agent server with the user's query.
    
    This is the core function that demonstrates using your application 
    through the A2A protocol.
    """
    # Get the latest user message
    user_message = None
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            user_message = msg
            break
    
    if not user_message:
        return {
            "messages": [AIMessage(content="No user message found to process.")]
        }
    
    try:
        # Prepare the A2A request
        send_message_payload = {
            'message': {
                'role': 'user',
                'parts': [
                    {'kind': 'text', 'text': user_message.content}
                ],
                'message_id': uuid4().hex,
            },
        }
        
        # Add task/context IDs if this is a follow-up message
        if state.get("task_context"):
            send_message_payload['message']['task_id'] = state["task_context"].get("task_id")
            send_message_payload['message']['context_id'] = state["task_context"].get("context_id")
        
        request = SendMessageRequest(
            id=str(uuid4()), 
            params=MessageSendParams(**send_message_payload)
        )
        
        # Call the A2A agent server
        logger.info(f"Sending query to A2A server: {user_message.content}")
        response = await state["a2a_client"].send_message(request)

        # Extract the response content
        if response.root and response.root.result:
            result = response.root.result
            
            # Update task context for multi-turn conversations
            task_context = {
                "task_id": result.id,
                "context_id": result.context_id
            }
            
            # Get the agent's response
            agent_response = "No response content found."
            
            # The response has 'artifacts' (plural) array, not 'artifact'
            try:
                agent_response = result.artifacts[0].parts[0].root.text
            except (IndexError, AttributeError):
                agent_response = "No response content found."
            
            return {
                "messages": [AIMessage(content=agent_response)],
                "task_context": task_context
            }
        else:
            return {
                "messages": [AIMessage(content="Received empty response from A2A server.")]
            }
            
    except Exception as e:
        logger.error(f"Error calling A2A agent: {e}")
        return {
            "messages": [AIMessage(content=f"Error communicating with A2A agent: {str(e)}")]
        }



def sync_a2a_call_wrapper(state: ClientState) -> Dict[str, Any]:
    """Synchronous wrapper for the async A2A call."""
    import asyncio
    
    # Check if we're already in an async context
    try:
        loop = asyncio.get_running_loop()
        # If we're in an async context, we need to use a different approach
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future = executor.submit(asyncio.run, call_a2a_agent_node(state))
            return future.result()
    except RuntimeError:
        # No event loop running, safe to use asyncio.run
        return asyncio.run(call_a2a_agent_node(state))


def build_client_agent_graph():
    """
    Build a minimal sync LangGraph that uses the A2A protocol to call your agent.
    
    This is the simplest implementation: User Input → A2A Call → Response
    """
    
    # Define the graph
    graph = StateGraph(ClientState)
    
    # Add only the A2A call node (no reasoning)
    graph.add_node("a2a_call", sync_a2a_call_wrapper)
    
    # Set direct entry to A2A call
    graph.set_entry_point("a2a_call")
    graph.add_edge("a2a_call", END)
    
    return graph.compile()


async def build_async_client_agent_graph():
    """
    Build a minimal async client agent graph that goes directly to A2A calls.
    
    This is the simplest implementation: User Input → A2A Call → Response
    """
    from langgraph.graph import StateGraph, END
    
    # Define async A2A call node
    async def async_a2a_call_node(state: ClientState) -> Dict[str, Any]:
        """Async A2A call node."""
        return await call_a2a_agent_node(state)
    
    # Define the graph - minimal version
    graph = StateGraph(ClientState)
    
    # Add only the A2A call node
    graph.add_node("a2a_call", async_a2a_call_node)
    
    # Set direct entry to A2A call (no reasoning step)
    graph.set_entry_point("a2a_call")
    graph.add_edge("a2a_call", END)
    
    return graph.compile()


async def demo_client_agent():
    """
    Demonstration function showing how to use the client agent.
    """
    print("🚀 Starting A2A Client Agent Demo")
    print("=" * 50)
    
    # Set up A2A client
    try:
        a2a_client = await setup_a2a_client()
        print("✅ Successfully connected to A2A server")
    except Exception as e:
        print(f"❌ Failed to connect to A2A server: {e}")
        print("Make sure your A2A server is running: uv run python -m app")
        return
    
    # Build the client graph
    client_graph = await build_async_client_agent_graph()
    print("✅ Client agent graph built successfully")
    
    # Example queries to test
    test_queries = [
        "What are the latest developments in artificial intelligence?",
        "Find me recent papers on transformer architectures",
        "What are the key benefits of using RAG systems?"
    ]
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n🔍 Test Query {i}: {query}")
        print("-" * 40)
        
        # Prepare initial state
        initial_state = {
            "messages": [HumanMessage(content=query)],
            "a2a_client": a2a_client,
            "task_context": {}
        }
        
        try:
            # Run the client agent
            result = await client_graph.ainvoke(initial_state)
            
            # Display results
            for message in result["messages"]:
                if isinstance(message, AIMessage):
                    print(f"🤖 {message.content}")
                    print()
        
        except Exception as e:
            print(f"❌ Error processing query: {e}")
        
        print("=" * 50)


async def interactive_client():
    """
    Interactive mode for testing the client agent.
    """
    print("🎯 Interactive A2A Client Agent")
    print("Type 'quit' to exit")
    print("=" * 40)
    
    # Set up A2A client
    try:
        a2a_client = await setup_a2a_client()
        print("✅ Connected to A2A server")
    except Exception as e:
        print(f"❌ Failed to connect: {e}")
        return
    
    # Build client graph
    client_graph = await build_async_client_agent_graph()
    task_context = {}
    
    while True:
        try:
            user_input = input("\n👤 You: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            if not user_input:
                continue
            
            # Prepare state
            state = {
                "messages": [HumanMessage(content=user_input)],
                "a2a_client": a2a_client,
                "task_context": task_context
            }
            
            # Run client agent
            result = await client_graph.ainvoke(state)
            
            # Update context for multi-turn conversation
            task_context = result.get("task_context", {})
            
            # Show response
            for message in result["messages"]:
                if isinstance(message, AIMessage):
                    print(f"🤖 Client Agent: {message.content}")
                    
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "interactive":
        asyncio.run(interactive_client())
    else:
        asyncio.run(demo_client_agent())

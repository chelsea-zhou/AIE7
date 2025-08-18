"""
Test script for the A2A Client Agent.

This script demonstrates how to create a simple agent that uses your 
application through the A2A protocol.
"""
import asyncio
import os
from client_agent import demo_client_agent, interactive_client


async def main():
    """Main function to run the A2A client test."""
    print("🔧 A2A Client Agent Test")
    print("Make sure your A2A server is running first!")
    print("Run: uv run python -m app")
    print()
    
    # Check if server is likely running
    try:
        import httpx
        async with httpx.AsyncClient() as client:
            response = await client.get("http://localhost:10000/.well-known/agent-card")
            if response.status_code == 200:
                print("✅ A2A server appears to be running")
            else:
                print("⚠️  A2A server may not be running properly")
    except Exception:
        print("❌ Cannot connect to A2A server at localhost:10000")
        print("Please start the server first: uv run python -m app")
        return
    
    print("\nChoose an option:")
    print("1. Run demo with predefined queries")
    print("2. Interactive mode")
    
    choice = input("Enter choice (1 or 2): ").strip()
    
    if choice == "2":
        await interactive_client()
    else:
        await demo_client_agent()


if __name__ == "__main__":
    asyncio.run(main())

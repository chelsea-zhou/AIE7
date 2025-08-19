"""LangGraph agent integration with production features."""

from typing import Dict, Any, List, Optional
import os

from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.tools.arxiv.tool import ArxivQueryRun
from langchain_core.tools import tool
from typing_extensions import TypedDict, Annotated
from langgraph.graph.message import add_messages

from .models import get_openai_model
from .rag import ProductionRAGChain

# Guardrails imports
try:
    from guardrails import Guard
    from guardrails.hub import (
        RestrictToTopic,
        DetectJailbreak,
        ProfanityFree,
        GuardrailsPII
    )
    GUARDRAILS_AVAILABLE = True
except ImportError:
    GUARDRAILS_AVAILABLE = False

# Logging setup for security monitoring
import logging
import json
from datetime import datetime

# Logging setup for security monitoring
import logging
import json
from datetime import datetime
import warnings

def setup_guardrails_logger():
    """Set up logger for Guardrails security events."""
    logger = logging.getLogger('guardrails_security')
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger

def log_security_event(event_type: str, query: str, result: str, threat_level: str = "medium"):
    """Log security events for monitoring and analysis."""
    logger = setup_guardrails_logger()
    security_event = {
        "timestamp": datetime.now().isoformat(),
        "event_type": event_type,
        "query_hash": hash(query) % 10000,  # Anonymized query identifier
        "result": result,
        "threat_level": threat_level,
        "query_length": len(query)
    }
    logger.info(f"SECURITY_EVENT: {json.dumps(security_event)}")
    return security_event


class AgentState(TypedDict):
    """State schema for agent graphs."""
    messages: Annotated[List[BaseMessage], add_messages]
    validation_failed: Optional[bool]


def create_rag_tool(rag_chain: ProductionRAGChain):
    """Create a RAG tool from a ProductionRAGChain."""
    
    @tool
    def retrieve_information(query: str) -> str:
        """Use Retrieval Augmented Generation to retrieve information from the student loan documents."""
        try:
            result = rag_chain.invoke(query)
            return result.content if hasattr(result, 'content') else str(result)
        except Exception as e:
            return f"Error retrieving information: {str(e)}"
    
    return retrieve_information


def get_default_tools(rag_chain: Optional[ProductionRAGChain] = None) -> List:
    """Get default tools for the agent.
    
    Args:
        rag_chain: Optional RAG chain to include as a tool
        
    Returns:
        List of tools
    """
    tools = []
    
    # Add Tavily search if API key is available
    if os.getenv("TAVILY_API_KEY"):
        tools.append(TavilySearchResults(max_results=5))
    
    # Add Arxiv tool
    tools.append(ArxivQueryRun())
    
    # Add RAG tool if provided
    if rag_chain:
        tools.append(create_rag_tool(rag_chain))
    
    return tools


def create_langgraph_agent(
    model_name: str = "gpt-4",
    temperature: float = 0.1,
    tools: Optional[List] = None,
    rag_chain: Optional[ProductionRAGChain] = None
):
    """Create a simple LangGraph agent.
    
    Args:
        model_name: OpenAI model name
        temperature: Model temperature
        tools: List of tools to bind to the model
        rag_chain: Optional RAG chain to include as a tool
        
    Returns:
        Compiled LangGraph agent
    """
    if tools is None:
        tools = get_default_tools(rag_chain)
    
    # Get model and bind tools
    model = get_openai_model(model_name=model_name, temperature=temperature)
    model_with_tools = model.bind_tools(tools)
    
    def call_model(state: AgentState) -> Dict[str, Any]:
        """Invoke the model with messages."""
        messages = state["messages"]
        response = model_with_tools.invoke(messages)
        return {"messages": [response]}
    
    def should_continue(state: AgentState):
        """Route to tools if the last message has tool calls."""
        last_message = state["messages"][-1]
        if getattr(last_message, "tool_calls", None):
            return "action"
        return END
    
    # Build graph
    graph = StateGraph(AgentState)
    tool_node = ToolNode(tools)
    
    graph.add_node("agent", call_model)
    graph.add_node("action", tool_node)
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", should_continue, {"action": "action", END: END})
    graph.add_edge("action", "agent")
    
    return graph.compile()

def helpfulness_node(state: AgentState) -> Dict[str, Any]:
    """Evaluate helpfulness of the latest response relative to the initial query."""
    # If we've exceeded loop limit, short-circuit with END decision marker
    if len(state["messages"]) > 10:
        return {"messages": [AIMessage(content="HELPFULNESS:END")]}    

    initial_query = state["messages"][0]
    final_response = state["messages"][-1]

    prompt_template = """
  Given an initial query and a final response, determine if the final response is extremely helpful or not. Please indicate helpfulness with a 'Y' and unhelpfulness as an 'N'.

  Initial Query:
  {initial_query}

  Final Response:
  {final_response}"""

    helpfulness_prompt_template = PromptTemplate.from_template(prompt_template)
    helpfulness_check_model = get_openai_model(model_name="gpt-4.1-mini", temperature=0.1)
    helpfulness_chain = (
        helpfulness_prompt_template | helpfulness_check_model | StrOutputParser()
    )

    helpfulness_response = helpfulness_chain.invoke(
        {
            "initial_query": initial_query.content,
            "final_response": final_response.content,
        }
    )

    decision = "Y" if "Y" in helpfulness_response else "N"
    return {"messages": [AIMessage(content=f"HELPFULNESS:{decision}")]}


def helpfulness_decision(state: AgentState):
    """Terminate on 'HELPFULNESS:Y' or loop otherwise; guard against infinite loops."""
    # Check loop-limit marker
    if any(getattr(m, "content", "") == "HELPFULNESS:END" for m in state["messages"][-1:]):
        return END

    last = state["messages"][-1]
    text = getattr(last, "content", "")
    if "HELPFULNESS:Y" in text:
        return "end"
    return "continue"


def route_to_action_or_helpfulness(state: AgentState):
    """Decide whether to execute tools or run the helpfulness evaluator."""
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "action"
    return "helpfulness"


def create_helpfulness_agent(
        model_name: str = "gpt-4",
        temperature: float = 0.1,
        tools: Optional[List] = None,
        rag_chain: Optional[ProductionRAGChain] = None):
    """Build an agent graph with an auxiliary helpfulness evaluation subgraph."""
    # Get model and bind tools
    if tools is None:
        tools = get_default_tools(rag_chain)
    model = get_openai_model(model_name=model_name, temperature=temperature)
    model_with_tools = model.bind_tools(tools)
    
    def call_model(state: AgentState) -> Dict[str, Any]:
        """Invoke the model with messages."""
        messages = state["messages"]
        response = model_with_tools.invoke(messages)
        return {"messages": [response]}

    graph = StateGraph(AgentState)
    tool_node = ToolNode(tools)
    graph.add_node("agent", call_model)
    graph.add_node("action", tool_node)
    graph.add_node("helpfulness", helpfulness_node)
    graph.set_entry_point("agent")
    graph.add_conditional_edges(
        "agent",
        route_to_action_or_helpfulness,
        {"action": "action", "helpfulness": "helpfulness"},
    )
    graph.add_conditional_edges(
        "helpfulness",
        helpfulness_decision,
        {"continue": "agent", "end": END, END: END},
    )
    graph.add_edge("action", "agent")
    return graph.compile()


def create_guardrails():
    """Create and configure Guardrails for input and output validation."""
    if not GUARDRAILS_AVAILABLE:
        return None, None, None
    
    # Input validation guards
    input_guard = Guard().use_many(
        RestrictToTopic(
            valid_topics=["student loans", "financial aid", "education financing", "loan repayment"],
            on_fail="exception"
        ),
        DetectJailbreak(on_fail="exception"),
        GuardrailsPII(
            entities=["CREDIT_CARD", "SSN", "PHONE_NUMBER"],
            on_fail="exception"
        )
    )
    
    # Output validation guards
    output_guard = Guard().use_many(
        ProfanityFree(on_fail="exception"),
        GuardrailsPII(
            entities=["CREDIT_CARD", "SSN", "PHONE_NUMBER"],
            on_fail="fix"
        )
    )
    
    # Combined guard for simple cases
    combined_guard = Guard().use_many(
        RestrictToTopic(
            valid_topics=["student loans", "financial aid", "education financing", "loan repayment"],
            on_fail="exception"
        ),
        DetectJailbreak(on_fail="exception"),
        ProfanityFree(on_fail="exception")
    )
    
    return input_guard, output_guard, combined_guard


def input_validation_node(state: AgentState) -> Dict[str, Any]:
    """Validate input messages using Guardrails."""
    if not GUARDRAILS_AVAILABLE:
        # If Guardrails not available, pass through
        return {"messages": []}
    
    try:
        input_guard, _, _ = create_guardrails()
        if input_guard is None:
            return {"messages": []}
        
        # Get the latest human message
        last_message = state["messages"][-1]
        if isinstance(last_message, HumanMessage):
            # Validate the input
            input_guard.validate(last_message.content)
            # Log successful validation
            log_security_event("input_validation", last_message.content, "PASSED", "none")
        
        # If validation passes, return empty messages (no changes)
        return {"messages": []}
        
    except Exception as e:
        # Log security event for blocked input
        if isinstance(state["messages"][-1], HumanMessage):
            query = state["messages"][-1].content
            # Determine threat level based on error type
            threat_level = "high" if any(word in str(e).lower() for word in ["jailbreak", "invalid topic"]) else "medium"
            log_security_event("input_validation", query, "BLOCKED", threat_level)
        
        # If validation fails, add an error message and mark as failed
        error_msg = AIMessage(content="Sorry, I cannot process that request. Please ask about student loans, financial aid, or education financing.")
        return {"messages": [error_msg], "validation_failed": True}


def output_validation_node(state: AgentState) -> Dict[str, Any]:
    """Validate output messages using Guardrails."""
    if not GUARDRAILS_AVAILABLE:
        # If Guardrails not available, pass through
        return {"messages": []}
    
    try:
        _, output_guard, _ = create_guardrails()
        if output_guard is None:
            return {"messages": []}
        
        # Get the latest AI message
        last_message = state["messages"][-1]
        if isinstance(last_message, AIMessage) and not hasattr(last_message, 'tool_calls'):
            # Validate and potentially fix the output
            validated_content = output_guard.validate(last_message.content)
            
            # Log output validation
            log_security_event("output_validation", last_message.content, "PASSED", "none")
            
            # If content was modified, update the message
            if validated_content != last_message.content:
                fixed_message = AIMessage(content=validated_content)
                log_security_event("output_validation", last_message.content, "FIXED", "medium")
                return {"messages": [fixed_message]}
        
        # If validation passes or no changes needed, return empty
        return {"messages": []}
        
    except Exception as e:
        # Log blocked output
        if isinstance(state["messages"][-1], AIMessage):
            content = state["messages"][-1].content
            log_security_event("output_validation", content, "BLOCKED", "high")
        
        # If validation fails, replace with safe message
        safe_msg = AIMessage(content="I apologize, but I cannot provide that response. Please ask me about student loans or financial aid.")
        return {"messages": [safe_msg]}


def should_validate_input(state: AgentState):
    """Check if we need to validate input."""
    # Check if validation already failed
    if state.get("validation_failed"):
        return END
    
    # Continue to agent node (validation happens there)
    return "agent"


def should_validate_output(state: AgentState):
    """Check if we need to validate output."""
    last_message = state["messages"][-1]
    
    # If it's an AI message without tool calls, validate it
    if isinstance(last_message, AIMessage) and not getattr(last_message, "tool_calls", None):
        return "output_validation"
    
    # If it has tool calls, go to tools
    if getattr(last_message, "tool_calls", None):
        return "action"
    
    return END


def create_guardrails_agent(
    model_name: str = "gpt-4",
    temperature: float = 0.1,
    tools: Optional[List] = None,
    rag_chain: Optional[ProductionRAGChain] = None
):
    """Create a LangGraph agent with Guardrails validation.
    
    This agent includes:
    - Input validation (topic restriction, jailbreak detection, PII protection)
    - Output validation (content moderation, PII redaction)
    - Graceful handling of validation failures
    
    Args:
        model_name: OpenAI model name
        temperature: Model temperature
        tools: List of tools to bind to the model
        rag_chain: Optional RAG chain to include as a tool
        
    Returns:
        Compiled LangGraph agent with Guardrails integration
    """
    if tools is None:
        tools = get_default_tools(rag_chain)
    
    # Get model and bind tools
    model = get_openai_model(model_name=model_name, temperature=temperature)
    model_with_tools = model.bind_tools(tools)
    
    def call_model(state: AgentState) -> Dict[str, Any]:
        """Invoke the model with messages."""
        messages = state["messages"]
        response = model_with_tools.invoke(messages)
        return {"messages": [response]}
    
    def should_continue_after_input_validation(state: AgentState):
        """Route after input validation - go to END if failed, agent if passed."""
        # Check the last message to see if it's a validation error
        if state["messages"]:
            last_message = state["messages"][-1]
            if isinstance(last_message, AIMessage) and "cannot process that request" in last_message.content:
                return END
        
        # Also check the validation_failed flag as backup
        if state.get("validation_failed"):
            return END
            
        return "agent"
    
    def should_continue_after_agent(state: AgentState):
        """Route after agent response - check for tool calls or go to output validation."""
        last_message = state["messages"][-1]
        
        # If it has tool calls, go to tools
        if getattr(last_message, "tool_calls", None):
            return "action"
        
        # If it's an AI message, validate output
        if isinstance(last_message, AIMessage):
            return "output_validation"
        
        return END
    
    # Build graph with separate nodes
    graph = StateGraph(AgentState)
    tool_node = ToolNode(tools)
    
    # Add nodes
    graph.add_node("input_validation", input_validation_node)
    graph.add_node("agent", call_model)
    graph.add_node("output_validation", output_validation_node)
    graph.add_node("action", tool_node)
    
    # Set entry point
    graph.set_entry_point("input_validation")
    
    # Add edges
    graph.add_conditional_edges(
        "input_validation",
        should_continue_after_input_validation,
        {"agent": "agent", END: END}
    )
    
    graph.add_conditional_edges(
        "agent",
        should_continue_after_agent,
        {"output_validation": "output_validation", "action": "action", END: END}
    )
    
    graph.add_edge("output_validation", END)
    graph.add_edge("action", "agent")
    
    return graph.compile()

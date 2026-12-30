"""Day 10 LangGraph agent: local LM Studio + safe simulated AKS tools.

This script builds a small LangGraph agent that:
1. Sends the conversation to a local OpenAI-compatible model.
2. Lets the model request one or more registered tools.
3. Executes only validated, simulated infrastructure tools.
4. Sends tool results back to the model until it produces a final answer.
"""

# Standard-library modules: JSON encoding, environment access, and thread IDs.
import json
import os
import uuid

# OpenAI client: used as an HTTP client for LM Studio's OpenAI-compatible API.
from openai import OpenAI
# Pydantic: defines strict schemas that validate tool arguments.
from pydantic import BaseModel, ConfigDict
# LangChain message types and LangGraph state/graph/checkpoint utilities.
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.memory import InMemorySaver

# Local, simulated infrastructure functions; these do not query Azure.
from infrastructure_tools import get_aks_nodes, get_node_events

# LM Studio model ID must be provided by the caller in an environment variable.
MODEL = os.getenv("LOCAL_MODEL_ID")
if not MODEL:
    raise SystemExit("Set LOCAL_MODEL_ID to the ID returned by LM Studio /v1/models")

# Create a client for the local LM Studio server.
# LM Studio normally does not require a real API key, so this placeholder is used.
client = OpenAI(base_url=os.getenv("LM_STUDIO_URL", "http://127.0.0.1:1234/v1"), api_key="lm-studio", timeout=120.0, max_retries=1)

# Safety limit for the number of tool execution rounds in one graph run.
MAX_TOOL_ROUNDS = 5

# Advertise two tools to the model using the OpenAI function-calling schema.
# The model can request these names, but the Python code still controls execution.
TOOLS = [
    {"type": "function", "function": {"name": "get_aks_nodes", "description": "Get simulated AKS node status, not live data.", "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "get_node_events", "description": "Get simulated Kubernetes events for a node returned by get_aks_nodes.", "parameters": {"type": "object", "properties": {"node_name": {"type": "string"}}, "required": ["node_name"], "additionalProperties": False}}},
]

# Strict Pydantic model: get_aks_nodes accepts no arguments.
class EmptyArgs(BaseModel):
    # Reject unknown fields rather than silently ignoring unexpected arguments.
    model_config = ConfigDict(extra="forbid")

# Strict Pydantic model: get_node_events requires a string node_name.
class NodeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    node_name: str


# Convert LangChain/LangGraph message objects into dictionaries that LM Studio
# understands over the OpenAI-compatible chat completions API.
def to_api_message(message):
    if isinstance(message, SystemMessage):
        return {"role": "system", "content": message.content}
    if isinstance(message, HumanMessage):
        return {"role": "user", "content": message.content}
    if isinstance(message, ToolMessage):
        return {"role": "tool", "tool_call_id": message.tool_call_id, "content": message.content}
    if isinstance(message, AIMessage):
        result = {"role": "assistant", "content": message.content or None}
        if message.tool_calls:
            # Tool calls use the OpenAI wire format: ID, name, and JSON arguments.
            result["tool_calls"] = [{"id": t["id"], "type": "function", "function": {"name": t["name"], "arguments": json.dumps(t["args"])}} for t in message.tool_calls]
        return result
    raise TypeError(f"Unsupported message type: {type(message)}")


# LLM graph node: asks the model what to do next.
def llm_node(state: MessagesState):
    print("[LLM] Reasoning...")
    response = client.chat.completions.create(
        model=MODEL, messages=[to_api_message(m) for m in state["messages"]],
        tools=TOOLS, tool_choice="auto", temperature=0, max_tokens=900,
    )
    # OpenAI responses have choices; the first choice contains the model output.
    message = response.choices[0].message
    calls = []
    # Parse each requested function call and normalize it for LangGraph.
    for t in message.tool_calls or []:
        try:
            args = json.loads(t.function.arguments)
        except json.JSONDecodeError:
            # Preserve malformed JSON as invalid arguments so the tool node can
            # return a structured error instead of letting json.loads crash later.
            args = {"_invalid_json": t.function.arguments}
        calls.append({"id": t.id, "name": t.function.name, "args": args})
    # Return a LangChain AIMessage; LangGraph appends it to the shared state.
    return {"messages": [AIMessage(content=message.content or "", tool_calls=calls)]}


# Tool dispatcher: validates names and arguments before calling local functions.
def execute_tool(name, args):
    if not isinstance(args, dict):
        raise ValueError("Arguments must be a JSON object")
    if name == "get_aks_nodes":
        # This call must have no extra arguments.
        EmptyArgs.model_validate(args)
        return get_aks_nodes()
    if name == "get_node_events":
        validated = NodeArgs.model_validate(args)
        # Restrict event lookups to node names that exist in the simulated dataset.
        if validated.node_name not in {"aks-node-01", "aks-node-02", "aks-node-03"}:
            raise ValueError("Node is outside simulated test scope")
        return get_node_events(validated.node_name)
    # Unknown tool names are rejected to prevent arbitrary function execution.
    raise ValueError(f"Unauthorized tool: {name}")


# Tool graph node: executes all tool calls requested in the latest AI message.
def tool_node(state: MessagesState):
    # The newest message is the AIMessage containing the model's tool_calls.
    last = state["messages"][-1]
    outputs = []
    for call in last.tool_calls:
        print(f"[TOOL] {call['name']}({call['args']})")
        try:
            # Success payload gives the model the actual simulated result.
            result = {"success": True, "data": execute_tool(call["name"], call["args"])}
        except (ValueError, TypeError) as exc:
            # Validation or dispatch errors are returned to the model as tool data.
            result = {"success": False, "error": str(exc)}
        # ToolMessage links this result to the exact tool call ID.
        outputs.append(ToolMessage(content=json.dumps(result), tool_call_id=call["id"]))
    return {"messages": outputs}


# Router: chooses whether to call tools, stop at the limit, or finish.
def route(state: MessagesState):
    last = state["messages"][-1]
    # If the latest AI output has no tool calls, the model is done answering.
    if not isinstance(last, AIMessage) or not last.tool_calls:
        return "end"
    # Count ToolMessages instead of AI tool calls so the counter reflects completed calls.
    completed_rounds = sum(isinstance(m, ToolMessage) for m in state["messages"])
    if completed_rounds >= MAX_TOOL_ROUNDS:
        return "limit"
    return "tools"


# Limit graph node: replaces another tool cycle with a clear terminal message.
def limit_node(state: MessagesState):
    return {"messages": [AIMessage(content="Stopped: maximum tool-call limit reached. Review the available evidence before retrying.")]}

# Graph construction: define nodes, the entry point, transitions, and memory.
builder = StateGraph(MessagesState)
builder.add_node("llm", llm_node)
builder.add_node("tools", tool_node)
builder.add_node("limit", limit_node)
builder.add_edge(START, "llm")
builder.add_conditional_edges("llm", route, {"tools": "tools", "limit": "limit", "end": END})
builder.add_edge("tools", "llm")
builder.add_edge("limit", END)

# Compile the graph. InMemorySaver preserves state for the configured thread ID.
graph = builder.compile(checkpointer=InMemorySaver())

# Run the agent only when this file is executed directly.
if __name__ == "__main__":
    # Initial user request instructs the model to inspect nodes and investigate failures.
    prompt = "Check the simulated AKS cluster. If any nodes are NotReady, retrieve their events and explain the likely cause."
    # Each invocation uses a unique conversation/thread ID and has a recursion ceiling.
    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": 20}
    result = graph.invoke({"messages": [
        # System instructions constrain behavior and identify the data as simulated.
        SystemMessage(content="You are an infrastructure investigation assistant. Tools return simulated data only, never live Azure observations. Use tools for facts. Do not invent results or perform changes."),
        # Human message supplies the task to the agent.
        HumanMessage(content=prompt),
    ]}, config=config)
    # The last message should be the final AI response.
    print("\n=== FINAL ANSWER ===\n", result["messages"][-1].content)
    # Diagnostic summary: count AI messages that contain tool calls.
    print("\nTool calls:", sum(len(m.tool_calls) for m in result["messages"] if isinstance(m, AIMessage)))

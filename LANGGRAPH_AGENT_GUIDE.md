# LangGraph Tool Agent: Complete Guide

This document explains [langgraph_tool_agent.py](langgraph_tool_agent.py) and the supporting [infrastructure_tools.py](infrastructure_tools.py).

The agent connects LangGraph to an LM Studio model that exposes an OpenAI-compatible chat API. It uses function calling to inspect simulated AKS data, validate tool requests, execute approved local functions, and return a final analysis.

> The infrastructure tools are simulations. The agent does not connect to Azure, Kubernetes, or an AKS cluster.

## 1. Architecture overview

The detailed flow diagram below is an animated standalone SVG, so it displays in Markdown viewers that do not render Mermaid. Animated arrows explain the possible control/data flow; they are illustrative and do not indicate live agent activity. The animation respects reduced-motion preferences. The Mermaid source that follows remains available for editors that support Mermaid.

[![Detailed animated LangGraph tool agent flow](langgraph-agent-flow.svg)](langgraph-agent-flow.svg)

The diagram traces startup and graph compilation, each model turn, routing, both tool schemas and validation paths, structured success/error results, the ToolMessage loop, and the final/limit exits. Open the linked SVG to view it at full size.

```mermaid
flowchart LR
    U[Initial system prompt + human prompt] --> G[LangGraph invoke]
    G --> L[llm node]
    L -->|API request| M[LM Studio\nOpenAI-compatible model]
    M -->|Text or tool calls| L
    L --> R{route}
    R -->|No tool calls| E[END]
    R -->|Tool calls and under limit| T[tools node]
    R -->|Limit reached| C[limit node]
    T -->|ToolMessage results| L
    C --> E

    subgraph Python Tool Boundary
        T --> D[execute_tool]
        D --> P[Pydantic validation]
        P --> A[get_aks_nodes or get_node_events]
        A --> S[Simulated AKS data]
    end
```

## 2. Execution sequence

```mermaid
sequenceDiagram
    actor User
    participant LangGraph
    participant LLM as LM Studio Model
    participant Tools as Tool Node
    participant Data as Simulated AKS Functions

    User->>LangGraph: Invoke graph with system and human messages
    LangGraph->>LLM: Send conversation plus tool definitions

    alt Model needs node status
        LLM-->>LangGraph: get_aks_nodes tool call
        LangGraph->>Tools: Execute tool call
        Tools->>Tools: Validate name and arguments
        Tools->>Data: get_aks_nodes()
        Data-->>Tools: Cluster and node statuses
        Tools-->>LangGraph: ToolMessage JSON success result
        LangGraph->>LLM: Send tool result and continue reasoning
    end

    alt A node is NotReady
        LLM-->>LangGraph: get_node_events with node_name
        LangGraph->>Tools: Execute tool call
        Tools->>Tools: Validate Pydantic model and node allowlist
        Tools->>Data: get_node_events(node_name)
        Data-->>Tools: Warning events
        Tools-->>LangGraph: ToolMessage JSON success result
        LangGraph->>LLM: Send events and continue reasoning
    end

    LLM-->>LangGraph: Final explanation with no tool calls
    LangGraph-->>User: Print final answer
```

## 3. Imports and dependencies

| Import or module | Purpose |
|---|---|
| `json` | Converts tool arguments and results to and from JSON |
| `os` | Reads environment variables such as `LOCAL_MODEL_ID` and `LM_STUDIO_URL` |
| `uuid` | Creates a unique LangGraph conversation/thread ID |
| `OpenAI` | Calls the LM Studio OpenAI-compatible API |
| `BaseModel`, `ConfigDict` | Define strict Pydantic argument-validation models |
| `AIMessage`, `HumanMessage`, `SystemMessage`, `ToolMessage` | Represent different roles in the LangGraph message state |
| `StateGraph`, `START`, `END`, `MessagesState` | Build and manage the graph |
| `InMemorySaver` | Checkpoint and persist state for the duration of a process |
| `get_aks_nodes`, `get_node_events` | Supply local simulated infrastructure data |

## 4. Model and client configuration

```python
MODEL = os.getenv("LOCAL_MODEL_ID")
```

`LOCAL_MODEL_ID` is required. The script stops immediately if it is missing because the model name used by LM Studio must match an ID returned by its `/v1/models` endpoint.

```python
client = OpenAI(
    base_url=os.getenv("LM_STUDIO_URL", "http://127.0.0.1:1234/v1"),
    api_key="lm-studio",
    timeout=120.0,
    max_retries=1,
)
```

- `LM_STUDIO_URL` is configurable and defaults to the local server.
- `api_key="lm-studio"` is a placeholder; LM Studio commonly does not require authentication.
- `timeout=120.0` allows slow local model inference.
- `max_retries=1` allows one retry after an initial request failure.

`MAX_TOOL_ROUNDS = 5` is used by the router as a tool-batch guard. It counts `ToolMessage` objects already in the state and checks that count before allowing another tool-node batch; it is not a strict cap on individual tool calls because a batch can contain multiple calls.

## 5. Tool definitions

`TOOLS` is a list of OpenAI-function schemas. It tells the model:

- Which function names exist
- What each function does
- Which arguments are accepted
- Whether arguments are required
- Whether additional fields are allowed

### `get_aks_nodes`

```text
Arguments: none
Result: simulated cluster and node status data
```

### `get_node_events`

```text
Required argument: node_name
Allowed by dispatcher: aks-node-01, aks-node-02, or aks-node-03
Result: simulated Kubernetes events for the selected node
```

The schema is an API advertisement. Pydantic and `execute_tool()` provide the actual Python-side enforcement.

## 6. Pydantic validation

Pydantic defines a strict contract for tool arguments.

### `EmptyArgs`

```python
class EmptyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
```

This model has no fields and rejects unexpected arguments. Therefore, `get_aks_nodes({"untrusted": True})` fails validation.

### `NodeArgs`

```python
class NodeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    node_name: str
```

This model:

- Requires `node_name`
- Requires it to be a string
- Rejects additional fields

Pydantic does not execute either tool. It protects the tool boundary before code calls the simulated functions.

## 7. Message conversion

`to_api_message()` translates LangChain/LangGraph messages into the JSON shape expected by LM Studio.

| LangChain message | OpenAI-compatible role |
|---|---|
| `SystemMessage` | `system` |
| `HumanMessage` | `user` |
| `ToolMessage` | `tool` |
| `AIMessage` | `assistant` |

For an `AIMessage` with tool calls, it also converts LangGraph's tool-call structure into OpenAI function-calling JSON:

```json
{
  "role": "assistant",
  "content": null,
  "tool_calls": [
    {
      "id": "call-id",
      "type": "function",
      "function": {
        "name": "get_aks_nodes",
        "arguments": "{}"
      }
    }
  ]
}
```

The function arguments are serialized to JSON because OpenAI-compatible APIs transport them as strings.

## 8. The `llm_node`

The LLM node performs one model reasoning turn.

```mermaid
flowchart TD
    A[Read MessagesState] --> B[Convert LangChain messages to API dictionaries]
    B --> C[Call LM Studio chat completions]
    C --> D[Read first choice]
    D --> E{Any tool_calls?}
    E -->|Yes| F[Parse each function arguments string]
    F --> G[Preserve malformed JSON as _invalid_json]
    G --> H[Create AIMessage with normalized tool calls]
    E -->|No| I[Create AIMessage with text content]
    H --> J[Append AIMessage to graph state]
    I --> J
```

Important behavior:

- `temperature=0` reduces randomness for this deterministic infrastructure task.
- `tool_choice="auto"` lets the model decide whether to answer or call a tool.
- `max_tokens=900` limits the model's response length.
- `message.content or ""` ensures empty content becomes a string.
- Malformed JSON is not raised immediately. It becomes `_invalid_json`, allowing the tool node to produce a normal structured error result.

## 9. The tool dispatcher

`execute_tool()` is the allowlist and validation boundary.

```mermaid
flowchart TD
    A[Tool name + arguments] --> B{Arguments dict?}
    B -->|No| X[Raise ValueError]
    B -->|Yes| C{name == get_aks_nodes?}
    C -->|Yes| D[Validate EmptyArgs]
    D --> E[Call get_aks_nodes]
    C -->|No| F{name == get_node_events?}
    F -->|Yes| G[Validate NodeArgs]
    G --> H{Node in simulated allowlist?}
    H -->|Yes| I[Call get_node_events]
    H -->|No| X
    F -->|No| J[Raise unauthorized-tool error]
```

### Validation stages

1. Confirm arguments are a dictionary.
2. Confirm the requested tool name is in the allowlist.
3. Confirm the arguments match the Pydantic schema.
4. Confirm event requests use a known simulated node name.
5. Call only the corresponding local Python function.

This is a deny-by-default design. An unknown tool name cannot execute arbitrary Python code.

## 10. The `tool_node`

The tool node handles every tool call in the latest `AIMessage`.

For each call, it:

1. Prints the requested tool and arguments.
2. Calls `execute_tool()`.
3. Creates a success payload or an error payload.
4. Creates a `ToolMessage` containing JSON.
5. Associates the result with the original tool call ID.

### Success payload

```json
{
  "success": true,
  "data": {}
}
```

### Error payload

```json
{
  "success": false,
  "error": "Node is outside simulated test scope"
}
```

Only `ValueError` and `TypeError` are converted into tool error messages. Unexpected programming exceptions should fail visibly and should not be silently treated as model-visible tool failures.

## 11. Simulated tool data

The supporting module contains no Azure connection.

### `get_aks_nodes()`

Returns:

| Cluster | Node | Status |
|---|---|---|
| `aks-demo` | `aks-node-01` | `Ready` |
| `aks-demo` | `aks-node-02` | `Ready` |
| `aks-demo` | `aks-node-03` | `NotReady` |

### `get_node_events("aks-node-03")`

Returns:

| Type | Reason | Message |
|---|---|---|
| `Warning` | `KubeletNotReady` | `Container runtime is not responding.` |
| `Warning` | `NodeNotReady` | `Node status changed to NotReady.` |

The simulated incident likely indicates a container-runtime or kubelet-related problem, but the agent should present this as a likely cause rather than proven live diagnosis.

## 12. Routing logic

`route()` inspects the latest message.

```mermaid
flowchart TD
    A[Read latest message] --> B{AIMessage with tool_calls?}
    B -->|No| C[Return end]
    C --> D[END]
    B -->|Yes| E[Count completed ToolMessages]
    E --> F{Count >= 5?}
    F -->|Yes| G[Return limit]
    G --> H[limit node]
    H --> I[END]
    F -->|No| J[Return tools]
    J --> K[tool node]
```

Important implementation detail:

```python
completed_rounds = sum(
    isinstance(message, ToolMessage)
    for message in state["messages"]
)
```

The counter counts individual tool result messages, not LLM reasoning turns. It therefore changes when each tool call finishes.

The guard runs before the next tool batch. Since `tool_node` can execute several calls in one batch, a batch can take the message count beyond five before the router checks it again. So the configured value does not guarantee a hard maximum of five individual tool calls.

## 13. Tool-batch guard

When the router sees a tool-call response and the existing `ToolMessage` count is at least five, it chooses `limit_node()` instead of starting another tool batch:

```text
Stopped: maximum tool-call limit reached.
Review the available evidence before retrying.
```

This is a guard against:

- Repeated tool calls
- Models that never finish reasoning
- Unnecessary or circular investigation loops

This is not a strict per-call limit. To enforce a hard maximum of five individual calls, the implementation would need to account for every call in a batch before executing it. The guard is separate from LangGraph's `recursion_limit=20`, which is a lower-level execution safety limit.

## 14. Graph construction

```mermaid
flowchart LR
    START --> L[llm]
    L -->|end| END
    L -->|tools| T[tools]
    L -->|limit| LM[limit]
    T --> L
    LM --> END
```

The graph is assembled as follows:

| Builder operation | Meaning |
|---|---|
| `add_node("llm", llm_node)` | Register the model reasoning node |
| `add_node("tools", tool_node)` | Register the tool execution node |
| `add_node("limit", limit_node)` | Register the limit-explanation node |
| `START -> llm` | Begin every invocation at the model |
| Conditional edge from `llm` | Choose tools, limit, or end |
| `tools -> llm` | Send tool results back for another model turn |
| `limit -> END` | Finish the run after the limit fallback |

`MessagesState` supplies a shared state whose `messages` list grows as the graph runs.

```python
graph = builder.compile(
    checkpointer=InMemorySaver()
)
```

`InMemorySaver` enables thread-based checkpointing inside one Python process. It is suitable for learning and testing, not durable production use.

## 15. Thread and invocation configuration

```python
config = {
    "configurable": {
        "thread_id": str(uuid.uuid4())
    },
    "recursion_limit": 20,
}
```

- A random thread ID isolates this invocation from other sessions.
- LangGraph can associate checkpoints with that ID.
- `recursion_limit=20` is a maximum graph execution depth.
- It is distinct from the `MAX_TOOL_ROUNDS` batch guard, which checks the accumulated `ToolMessage` count before the next tool batch.

## 16. Initial prompts

The system prompt establishes the agent's role and boundaries:

```text
You are an infrastructure investigation assistant.
Tools return simulated data only, never live Azure observations.
Use tools for facts.
Do not invent results or perform changes.
```

The human prompt asks the model to:

1. Check the simulated cluster.
2. Identify `NotReady` nodes.
3. Fetch events for those nodes.
4. Explain a likely cause.

The system message has higher priority as behavioral guidance, while the human message defines the immediate task.

## 17. Complete state lifecycle

```mermaid
flowchart LR
    I[Initial state\nsystem + human messages] --> L1[LLM tool request]
    L1 --> T1[ToolMessage success or error]
    T1 --> L2[LLM sees result]
    L2 -->|Another tool call| T2[ToolMessage]
    T2 --> L3[LLM sees result]
    L3 --> F[Final AIMessage]
    F --> O[Print final answer]
```

The graph state can therefore contain:

- System instructions
- The user's task
- AI reasoning/tool-request messages
- Tool result messages
- The final answer

The model receives the complete accumulated message history on every `llm_node` call.

## 18. Example intended flow

```text
1. Model receives the system prompt and investigation request.
2. Model calls get_aks_nodes().
3. Tool node validates and returns:
   - aks-node-01: Ready
   - aks-node-02: Ready
   - aks-node-03: NotReady
4. Model identifies aks-node-03.
5. Model calls get_node_events("aks-node-03").
6. Tool node validates the node and returns two Warning events.
7. Model explains that the container runtime or kubelet is likely not responding.
8. Model returns a final message without tool calls.
9. route() returns "end".
10. LangGraph returns the final state.
```

## 19. Pydantic usage and boundaries

Pydantic currently validates:

- Whether `get_aks_nodes` has extra arguments
- Whether `get_node_events` receives `node_name`
- Whether `node_name` has the correct Python type
- Whether unknown fields are accepted or rejected

Pydantic does not currently validate:

- LM Studio response structure
- Tool-call IDs or function names as a complete typed model
- Tool result schemas
- Environment configuration
- Graph state beyond `MessagesState`
- LLM-generated status values or event structures

Those would be valuable production hardening steps.

### Recommended Pydantic models

```python
from typing import Literal

class AKSNode(BaseModel):
    name: str
    status: Literal["Ready", "NotReady"]

class AKSNodesResult(BaseModel):
    cluster: str
    nodes: list[AKSNode]

class ToolSuccess(BaseModel):
    success: Literal[True]
    data: dict

class ToolFailure(BaseModel):
    success: Literal[False]
    error: str
```

A tool result union could ensure every tool message is either a structured success or a structured failure.

## 20. Security and safety model

```mermaid
flowchart TD
    M[Model output] --> J[JSON parsing]
    J --> N[Tool name allowlist]
    N --> A[Pydantic argument validation]
    A --> O[Node-name allowlist]
    O --> L[Approved local function]
    L --> R[Serialized result]

    X[Unknown tool] --> X1[Rejected]
    Y[Wrong arguments] --> Y1[Rejected]
    Z[Unknown node] --> Z1[Rejected]
```

The following protections exist:

- No arbitrary tool names are executed.
- Pydantic rejects unknown arguments and missing required fields.
- The event tool is restricted to the simulated node allowlist.
- A tool-batch guard checks for five accumulated `ToolMessage` objects before permitting another batch; a multi-call batch can exceed that count.
- Graph recursion is limited to twenty executions.
- The tools provide only simulated values.
- System instructions tell the model not to invent live observations or make changes.

No system can be considered safe solely because the model uses these instructions. The Python dispatcher is the important enforcement boundary.

## 21. Production improvements

Before using a pattern like this in production, consider:

1. **Typed configuration**
   - Validate `LOCAL_MODEL_ID`
   - Validate `LM_STUDIO_URL`
   - Add bounds to tool and recursion limits

2. **Typed model responses**
   - Validate choices
   - Validate tool-call IDs and names
   - Validate arguments as JSON

3. **Typed tool results**
   - Validate node status values
   - Validate event types and fields
   - Return consistent success/error models

4. **Durable checkpoint storage**
   - Replace `InMemorySaver` with persistent storage such as a database-backed checkpointer

5. **Logging and observability**
   - Log tool requests and durations
   - Assign trace or request IDs
   - Avoid logging secrets or sensitive infrastructure data

6. **Retry and timeout policy**
   - Add provider-specific retry rules
   - Distinguish validation errors from network errors

7. **Live infrastructure controls**
   - Use read-only credentials
   - Require authorization for every tool
   - Consider human approval for destructive operations
   - Never expose write operations to an unconstrained agent

## 22. Running the agent

Set the required model ID:

```bash
export LOCAL_MODEL_ID="your-model-id"
```

Optionally change the LM Studio URL:

```bash
export LM_STUDIO_URL="http://127.0.0.1:1234/v1"
```

Run the script:

```bash
python langgraph_tool_agent.py
```

The script prints:

- Model and tool progress
- A final answer
- The number of AI messages that requested tools

## 23. Quick mental model

```text
LLM decides
    -> Python validates
    -> Python executes
    -> Tool result enters state
    -> LLM decides again
```

LangGraph manages the loop. LangChain message classes define state entries. Pydantic validates arguments. LM Studio supplies reasoning and tool-call decisions. The Python dispatcher ensures that only approved local functions can run.

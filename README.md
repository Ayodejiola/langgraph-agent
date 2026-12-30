# LangGraph Tool-Calling Agent

A small, local-first example of an LLM agent built with LangGraph, LM Studio, and Pydantic. The agent can inspect simulated AKS node status, request simulated Kubernetes events, and explain the evidence it receives.

> **Safety note:** This project uses simulated infrastructure data only. It does not connect to Azure or Kubernetes and cannot make infrastructure changes.

## Architecture

The animated diagram illustrates the complete path from startup and graph setup through model requests, validation, tool execution, the result loop, and termination. The animation shows possible flow; it is not live runtime telemetry.

![Animated LangGraph agent flow](linkedin-agent-flow.gif)

For a social post, download and upload the [animated GIF](linkedin-agent-flow.gif) or the [static PNG](linkedin-agent-diagram.png). The [SVG source](langgraph-agent-flow.svg) is also available.

For the in-depth explanation, see the [complete agent guide](LANGGRAPH_AGENT_GUIDE.md).

## What it demonstrates

- A LangGraph state machine with model, tool, and limit nodes
- OpenAI-compatible chat completions using a local LM Studio server
- Model-requested function calls with an explicit Python allowlist
- Pydantic validation of tool arguments
- Tool results returned to the model as correlated messages
- In-memory checkpointing and bounded graph execution

## Project layout

```text
.
├── langgraph_tool_agent.py       # Agent, graph, model client, and tool dispatcher
├── infrastructure_tools.py       # Deterministic simulated AKS data
├── langgraph-agent-flow.svg      # Detailed animated runtime diagram
├── linkedin-agent-flow.gif       # Full-canvas animated export for sharing
├── linkedin-agent-diagram.png    # Static diagram export for social sharing
├── LANGGRAPH_AGENT_GUIDE.md      # Full architecture and code walkthrough
├── requirements.txt              # Python dependencies
└── .gitignore
```

## Requirements

- Python 3.10 or newer
- [LM Studio](https://lmstudio.ai/) with a tool-calling-capable model loaded
- LM Studio's local server enabled (default: `http://127.0.0.1:1234/v1`)

## Quick start

From the project directory:

1. Create and activate a virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Start the LM Studio local server. Confirm the model ID exposed by the server:

   ```bash
   curl http://127.0.0.1:1234/v1/models
   ```

4. Set the exact model ID returned by that endpoint:

   ```bash
   export LOCAL_MODEL_ID="your-model-id"
   ```

   To use a non-default server URL:

   ```bash
   export LM_STUDIO_URL="http://127.0.0.1:1234/v1"
   ```

5. Run the example:

   ```bash
   python langgraph_tool_agent.py
   ```

The agent asks for node status, retrieves events for any simulated `NotReady` node, and prints its final evidence-based explanation.

## Simulated scenario

The sample data in `infrastructure_tools.py` contains:

| Node | Status |
|---|---|
| `aks-node-01` | Ready |
| `aks-node-02` | Ready |
| `aks-node-03` | NotReady |

The simulated events for `aks-node-03` report that the container runtime is not responding. This is example data, not a live diagnosis.

## Safety and limitations

- Only `get_aks_nodes` and `get_node_events` are registered and dispatched.
- Tool arguments are validated before the local functions are called.
- Event lookups are restricted to the three simulated node names.
- `InMemorySaver` stores checkpoints in process memory; state is lost when the process exits.
- `MAX_TOOL_ROUNDS` checks the accumulated tool-result count before starting another tool batch. It is not a strict maximum on individual calls if a batch contains multiple calls.
- The example is educational and is not production-ready infrastructure automation.

## Documentation

- [Complete guide with detailed animated diagram](LANGGRAPH_AGENT_GUIDE.md)
- [Agent implementation](langgraph_tool_agent.py)
- [Simulated tool implementation](infrastructure_tools.py)

## License

No license has been assigned yet. Unless a license is added, standard copyright restrictions apply.

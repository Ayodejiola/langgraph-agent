"""Simulated infrastructure tools. No Azure connection."""

def get_aks_nodes():
    return {"cluster": "aks-demo", "nodes": [
        {"name": "aks-node-01", "status": "Ready"},
        {"name": "aks-node-02", "status": "Ready"},
        {"name": "aks-node-03", "status": "NotReady"},
    ]}

def get_node_events(node_name: str):
    events = {"aks-node-03": [
        {"type": "Warning", "reason": "KubeletNotReady", "message": "Container runtime is not responding."},
        {"type": "Warning", "reason": "NodeNotReady", "message": "Node status changed to NotReady."},
    ]}
    return {"node": node_name, "events": events.get(node_name, [])}

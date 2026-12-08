"""Grafo LangGraph del agente.

Compila todos los nodos en un StateGraph con routing condicional.

Flujo:
    input_guard → router → (rag_tool | web_search | both) → gather → synthesize → output_guard
"""

from __future__ import annotations

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from backend.agent.state import AgentState, Route
from backend.agent.nodes.router import router_node
from backend.agent.nodes.rag_tool import rag_tool_node
from backend.agent.nodes.gather import gather_node
from backend.agent.nodes.synthesize import synthesize_node
from backend.agent.nodes.output_guard import output_guard_node


def _route_after_router(state: AgentState) -> list[str]:
    """Decide qué nodos ejecutar según la ruta elegida.

    Retorna una lista de nombres de nodo para ejecutar en paralelo.
    """
    route: Route = state.get("route", "rag")

    if route == "rag":
        return ["rag_tool"]
    elif route == "web":
        return ["rag_tool"]  # Placeholder: F3 agrega web_search
    elif route == "both":
        return ["rag_tool"]  # Placeholder: F3 agrega rag_tool + web_search
    return ["rag_tool"]


def _route_after_tools(state: AgentState) -> str:
    """Después de las tools, siempre vamos a gather."""
    return "gather"


def _route_after_gather(state: AgentState) -> str:
    """Después de gather, vamos a synthesize."""
    return "synthesize"


def _route_after_synthesize(state: AgentState) -> str:
    """Después de synthesize, vamos al output_guard."""
    return "output_guard"


def build_agent() -> StateGraph:
    """Construye y compila el grafo del agente."""

    builder = StateGraph(AgentState)

    # ── Nodos ────────────────────────────────────────────────
    builder.add_node("router", router_node)
    builder.add_node("rag_tool", rag_tool_node)
    builder.add_node("gather", gather_node)
    builder.add_node("synthesize", synthesize_node)
    builder.add_node("output_guard", output_guard_node)

    # ── Aristas ──────────────────────────────────────────────
    builder.set_entry_point("router")

    # Router → tools (condicional)
    builder.add_conditional_edges(
        "router",
        _route_after_router,
        {
            "rag_tool": "rag_tool",
            # "web_search": "web_search",  # F3
        },
    )

    # Tools → gather
    builder.add_edge("rag_tool", "gather")

    # gather → synthesize → output_guard → END
    builder.add_edge("gather", "synthesize")
    builder.add_edge("synthesize", "output_guard")
    builder.add_edge("output_guard", END)

    # ── Checkpointer para memoria ────────────────────────────
    memory = MemorySaver()

    # ── Compilar ─────────────────────────────────────────────
    graph = builder.compile(checkpointer=memory)

    return graph


# Instancia global del agente
agent = build_agent()
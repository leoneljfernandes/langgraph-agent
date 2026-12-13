"""Grafo LangGraph del agente.

Compila todos los nodos en un StateGraph con routing condicional.

Flujo:
    input_guard → router → (rag_tool | web_search | both) → gather → synthesize → output_guard
"""

from __future__ import annotations

from langgraph.graph import StateGraph, END

from backend.agent.instrumentation import instrument_node
from backend.agent.state import AgentState, Route
from backend.agent.nodes.input_guard import input_guard_node
from backend.agent.nodes.router import router_node
from backend.agent.nodes.rag_tool import rag_tool_node
from backend.agent.nodes.web_search import web_search_node
from backend.agent.nodes.gather import gather_node
from backend.agent.nodes.synthesize import synthesize_node
from backend.agent.nodes.output_guard import output_guard_node


def _route_input_guard(state: AgentState) -> str:
    """Si el input guard bloqueó, terminamos. Si no, vamos al router."""
    if state.get("guard_blocked", False):
        return "__end__"
    return "router"


def _route_after_router(state: AgentState) -> list[str]:
    """Decide qué nodos ejecutar según la ruta elegida.

    Retorna una lista de nombres de nodo para ejecutar en paralelo.
    """
    route: Route = state.get("route", "rag")

    if route == "rag":
        return ["rag_tool"]
    elif route == "web":
        return ["web_search"]
    elif route == "both":
        return ["rag_tool", "web_search"]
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
    # Cada nodo abre su span `node.<nombre>`, hijo de `agent.run`
    nodes = {
        "input_guard": input_guard_node,
        "router": router_node,
        "rag_tool": rag_tool_node,
        "web_search": web_search_node,
        "gather": gather_node,
        "synthesize": synthesize_node,
        "output_guard": output_guard_node,
    }
    for name, fn in nodes.items():
        builder.add_node(name, instrument_node(name, fn))

    # ── Aristas ──────────────────────────────────────────────
    builder.set_entry_point("input_guard")

    # Input guard → router (o END si bloqueó)
    builder.add_conditional_edges(
        "input_guard",
        _route_input_guard,
        {
            "router": "router",
            "__end__": END,
        },
    )

    # Router → tools (condicional, puede ir a paralelo)
    builder.add_conditional_edges(
        "router",
        _route_after_router,
        {
            "rag_tool": "rag_tool",
            "web_search": "web_search",
        },
    )

    # Tools → gather (ambos confluyen)
    builder.add_edge("rag_tool", "gather")
    builder.add_edge("web_search", "gather")

    # gather → synthesize → output_guard → END
    builder.add_edge("gather", "synthesize")
    builder.add_edge("synthesize", "output_guard")
    builder.add_edge("output_guard", END)

    # ── Compilar ─────────────────────────────────────────────
    # Sin checkpointer: cada ejecución recibe un estado inicial completo.
    # La memoria entre turnos vive en la base: load_history la carga en
    # conversation_history y save_exchange guarda el intercambio.
    graph = builder.compile()

    return graph


# Instancia global del agente
agent = build_agent()
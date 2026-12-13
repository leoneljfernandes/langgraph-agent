"""El historial de conversación entra una sola vez al prompt y el juez lo ve."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from backend.agent.history import format_history
from backend.agent.nodes import output_guard as guard_mod
from backend.agent.nodes import synthesize as synth_mod
from backend.agent.nodes.gather import gather_node
from backend.agent.nodes.output_guard import output_guard_node
from backend.agent.nodes.synthesize import synthesize_node
from backend.guardrails import output as judge_mod
from tests.test_stream import base_state

HIST = [{"role": "user", "content": "me llamo Ana"}, {"role": "assistant", "content": "Hola Ana"}]


def test_format_history_empty():
    assert format_history([]) == ""


def test_format_history_labels_and_limits():
    history = [{"role": "user", "content": f"m{i} " + "x" * 600} for i in range(8)]
    lines = format_history(history).split("\n")

    assert lines[0] == "Historial de la conversación:"
    assert len(lines) == 7  # encabezado + últimos 6 mensajes
    assert lines[1].startswith("Usuario: m2 ")
    assert all(len(line) == len("Usuario: ") + 500 for line in lines[1:])
    assert format_history(HIST).endswith("Usuario: me llamo Ana\nAsistente: Hola Ana")


def test_gather_context_has_no_history():
    out = asyncio.run(gather_node(base_state() | {"conversation_history": HIST}))
    assert "Historial" not in out["context"]


def test_synthesize_prompt_contains_history_once(monkeypatch):
    prompts = []

    async def create(**kwargs):
        prompts.append(kwargs["messages"][0]["content"])

        async def gen():
            yield SimpleNamespace(choices=[])

        return gen()

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(synth_mod, "_get_client", lambda: fake)

    async def run():
        state = await gather_node(base_state() | {"conversation_history": HIST})
        await synthesize_node(state)

    asyncio.run(run())

    assert prompts[0].count("Usuario: me llamo Ana") == 1


def test_conversation_question_is_not_flagged(monkeypatch):  # Foco de revisión 2
    async def fake_check(response, context):
        return None if "Ana" in context else "nombre no respaldado"

    monkeypatch.setattr(guard_mod, "check_hallucination", fake_check)
    state = base_state() | {"conversation_history": HIST, "context": "", "response": "Te llamás Ana."}
    out = asyncio.run(output_guard_node(state))

    assert out["hallucination_warning"] is None


def test_judge_receives_history_after_long_context(monkeypatch):
    # top_k fragmentos llenos superan los 4000 caracteres: el historial va al final.
    seen = []

    def create(**kwargs):
        seen.append(kwargs["messages"][1]["content"])
        message = SimpleNamespace(content="ok|safe")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(judge_mod, "_get_client", lambda: fake)
    state = base_state() | {
        "conversation_history": HIST,
        "context": "x" * 6000,
        "response": "Te llamás Ana, según lo que me contaste antes en esta conversación.",
    }
    asyncio.run(output_guard_node(state))

    assert "Usuario: me llamo Ana" in seen[0]

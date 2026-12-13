"""Tests del chunker de markdown (sin red ni API keys)."""

import pytest

from backend.chunking import Chunk, split_markdown

PARAS = "\n\n".join(f"Párrafo {i}. " + "palabra " * 30 for i in range(10))


def _tail(s: str, k: int) -> str:
    """Últimos k caracteres, avanzando hasta después del primer espacio."""
    parts = s[-k:].split(None, 1)
    return parts[1] if len(parts) > 1 else ""


def test_overlap_param_is_respected():
    a = split_markdown(PARAS, chunk_size=400, overlap=0)
    b = split_markdown(PARAS, chunk_size=400, overlap=120)
    assert len(a) > 1 and len(b) > 1
    assert not any(n.text.startswith(_tail(p.text, 120)) for p, n in zip(a, a[1:]))
    assert all(n.text.startswith(_tail(p.text, 120)) for p, n in zip(b, b[1:]))


def test_chunk_size_is_respected():
    assert all(len(c.text) <= 400 for c in split_markdown(PARAS, chunk_size=400, overlap=120))


def test_code_fence_is_never_split_when_it_fits():
    code = "```python\n" + "x = 1\n" * 40 + "```"
    text = "Intro. " * 100 + "\n\n" + code + "\n\nCierre."
    chunks = split_markdown(text, chunk_size=800, overlap=100)
    assert sum(code in c.text for c in chunks) == 1


def test_every_chunk_has_balanced_fences():
    big = "```python\n" + "y = 2\n" * 300 + "```"
    chunks = split_markdown(big, chunk_size=400, overlap=50)
    assert len(chunks) > 1
    assert all(c.text.count("```") % 2 == 0 for c in chunks)
    assert all(c.text.startswith("```python\n") and len(c.text) <= 400 for c in chunks)
    assert sum(c.text.count("y = 2") for c in chunks) == 300


def test_overlap_never_drags_a_closing_fence():
    text = "```python\n" + "x = 1\n" * 10 + "```\n\nUna frase corta final.\n\n" + "palabra " * 40
    chunks = split_markdown(text, chunk_size=400, overlap=200)
    assert len(chunks) > 1
    assert all(c.text.count("```") % 2 == 0 for c in chunks)


def test_oversized_prose_is_split_by_sentences_and_words():
    text = "Una oración normal de prueba. " * 40 + "\n\n" + "sinpunto " * 100
    chunks = split_markdown(text, chunk_size=300, overlap=60)
    assert len(chunks) > 1
    assert all(len(c.text) <= 300 for c in chunks)
    assert all(n.text.startswith(_tail(p.text, 60)) for p, n in zip(chunks, chunks[1:]))


def test_heading_goes_with_its_content():
    chunks = split_markdown(
        "# A\n\nintro " * 10 + "\n\n## B\n\n" + "contenido b " * 10, chunk_size=800, overlap=0
    )
    b = next(c for c in chunks if "contenido b" in c.text)
    assert b.headings == "A > B" and b.content.startswith("A > B\n\n")
    assert all(c.text.strip() not in ("# A", "## B") for c in chunks)


def test_content_without_headings_is_the_text():
    assert Chunk("cuerpo").content == "cuerpo"


def test_sibling_heading_replaces_previous_level():
    body = "texto de la sección " * 5
    text = f"# A\n\n## B\n\n{body}\n\n## C\n\n{body}\n\n# D\n\n{body}"
    chunks = split_markdown(text, chunk_size=800, overlap=0)
    assert [c.headings for c in chunks] == ["A > B", "A > C", "D"]


def test_hash_inside_code_is_not_a_heading():
    chunks = split_markdown(
        "# Real\n\n```bash\n# comentario\necho hola\n```\n\n" + "texto " * 20,
        chunk_size=800,
        overlap=0,
    )
    assert {c.headings for c in chunks} == {"Real"}


def test_overlap_not_carried_across_sections():
    text = "## A\n\n" + "alfa " * 40 + "\n\n## B\n\n" + "beta " * 40
    chunks = split_markdown(text, chunk_size=800, overlap=100)
    b = next(c for c in chunks if c.headings == "B")
    assert b.text.startswith("beta") and "alfa" not in b.text


def test_no_overlap_after_code_block():
    code = "```python\n" + "x = 1\n" * 40 + "```"
    chunks = split_markdown(code + "\n\n" + "prosa " * 40, chunk_size=300, overlap=100)
    assert len(chunks) == 2
    assert chunks[1].text.startswith("prosa")


def test_empty_and_tiny_text():
    assert split_markdown("   ", chunk_size=800, overlap=200) == []
    assert split_markdown("corto", chunk_size=800, overlap=200) == []


LIST = "\n".join(f"- Elemento {i}: descripción breve del elemento" for i in range(30))
TABLE = "| Nombre | Uso |\n|---|---|\n" + "\n".join(
    f"| opcion_{i} | configura el valor {i} |" for i in range(30)
)


@pytest.mark.parametrize("block", [LIST, TABLE], ids=["lista", "tabla"])
def test_oversized_list_and_table_keep_their_lines(block):
    # min_chars=0: aquí se prueba el corte, no el filtro de chunks cortos
    chunks = split_markdown(block, chunk_size=300, overlap=0, min_chars=0)
    assert len(chunks) > 1
    assert all(len(c.text) <= 300 for c in chunks)
    assert "\n".join(c.text for c in chunks) == block


def test_overlap_keeps_line_breaks_in_oversized_list():
    chunks = split_markdown(LIST, chunk_size=300, overlap=100)
    assert all(len(c.text) <= 300 for c in chunks)
    assert all("\n- Elemento" in c.text for c in chunks)
    assert all(n.text.startswith(_tail(p.text, 100)) for p, n in zip(chunks, chunks[1:]))


def test_short_code_only_section_is_kept():
    code = "```bash\npip install -U langgraph\n```"
    chunks = split_markdown(f"## Install\n\n{code}", chunk_size=800, overlap=200)
    assert chunks == [Chunk(code, "Install")]

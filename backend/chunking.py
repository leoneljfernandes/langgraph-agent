"""Chunker de markdown: respeta secciones, bloques de código y el overlap."""

from __future__ import annotations

import re
from dataclasses import dataclass

_HEADING = re.compile(r"^(#{1,6}) (.*)$")
FENCE = re.compile(r"^\s*(`{3,})(.*)$")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    text: str
    headings: str = ""  # "Título > Sección > Subsección" o ""

    @property
    def content(self) -> str:
        """Texto que se embebe: la ruta de headings más el cuerpo."""
        return f"{self.headings}\n\n{self.text}" if self.headings else self.text


@dataclass(frozen=True)
class _Block:
    text: str
    is_code: bool = False
    sep: str = "\n\n"  # separador respecto del bloque anterior


def split_code_segments(text: str) -> list[tuple[bool, str]]:
    """Separa el texto en tramos (es_código, texto), sin perder ninguna línea."""
    segments: list[tuple[bool, list[str]]] = []
    fence = ""  # marcador del fence abierto, o ""
    for line in text.split("\n"):
        marker = FENCE.match(line)
        is_code = bool(fence or marker)
        if fence:
            if marker and marker[1].startswith(fence) and not marker[2].strip():
                fence = ""
        elif marker:
            fence = marker[1]
        if not segments or segments[-1][0] != is_code:
            segments.append((is_code, []))
        segments[-1][1].append(line)
    return [(is_code, "\n".join(lines)) for is_code, lines in segments]


def split_markdown(
    text: str, *, chunk_size: int, overlap: int, min_chars: int = 50
) -> list[Chunk]:
    """Divide markdown en chunks de hasta chunk_size caracteres."""
    chunks: list[Chunk] = []
    for headings, blocks in _sections(text):
        atoms = [a for b in blocks for a in _fit(b, chunk_size, overlap)]
        bodies = _pack(atoms, chunk_size, overlap)
        # min_chars solo descarta secciones enteras: nunca un pedazo de una partida.
        # El código se conserva aunque sea corto (p. ej. un comando de instalación)
        if len(bodies) == 1 and len(bodies[0]) < min_chars and not _has_fence(bodies[0]):
            continue
        chunks.extend(Chunk(body, headings) for body in bodies)
    return chunks


def _has_fence(text: str) -> bool:
    return any(FENCE.match(line) for line in text.split("\n"))


def _sections(text: str) -> list[tuple[str, list[_Block]]]:
    """Agrupa los bloques (párrafos y código) bajo su ruta de headings."""
    sections: list[tuple[str, list[_Block]]] = []
    stack: list[tuple[int, str]] = []
    blocks: list[_Block] = []
    lines: list[str] = []
    fence = ""  # marcador del fence abierto, o ""

    def flush_block(is_code: bool = False) -> None:
        body = "\n".join(lines).strip("\n").rstrip()
        if body:
            blocks.append(_Block(body, is_code))
        lines.clear()

    def flush_section() -> None:
        flush_block()
        if blocks:
            sections.append((" > ".join(t for _, t in stack if t), blocks.copy()))
            blocks.clear()

    for line in text.splitlines():
        marker = FENCE.match(line)
        if fence:
            lines.append(line)
            closes = marker and marker[1].startswith(fence) and not marker[2].strip()
            if closes:
                flush_block(is_code=True)
                fence = ""
        elif marker:
            flush_block()
            fence = marker[1]
            lines.append(line)
        elif heading := _HEADING.match(line):
            flush_section()
            level = len(heading[1])
            stack = [h for h in stack if h[0] < level]
            stack.append((level, heading[2].strip()))
        elif line.strip():
            lines.append(line)
        else:
            flush_block()

    if fence:  # fence sin cerrar: se cierra para que los chunks queden balanceados
        lines.append(fence)
        flush_block(is_code=True)
    flush_section()
    return sections


def _fit(block: _Block, chunk_size: int, overlap: int) -> list[_Block]:
    """Parte un bloque que por sí solo supera chunk_size."""
    if len(block.text) <= chunk_size:
        return [block]
    if block.is_code:
        return _split_code(block.text, chunk_size)

    # Primero por líneas, para no aplastar listas ni tablas
    atoms: list[_Block] = []
    for line in block.text.split("\n"):
        if len(line) <= chunk_size:
            atoms.append(_Block(line, sep="\n"))
        else:
            atoms.extend(_split_line(line, chunk_size))
    atoms[0] = _Block(atoms[0].text)
    return atoms


def _split_line(line: str, chunk_size: int) -> list[_Block]:
    """Parte una línea demasiado larga por oraciones y, si hace falta, por palabras."""
    atoms: list[_Block] = []
    for sentence in _SENTENCE_END.split(line.rstrip()):
        if len(sentence) <= chunk_size:
            atoms.append(_Block(sentence, sep=" "))
            continue
        for word in sentence.split():
            # Una "palabra" más larga que el chunk se corta por caracteres
            atoms.extend(
                _Block(word[i : i + chunk_size], sep=" ")
                for i in range(0, len(word), chunk_size)
            )
    atoms[0] = _Block(atoms[0].text, sep="\n")
    return atoms


def _split_code(code: str, chunk_size: int) -> list[_Block]:
    """Parte un bloque de código por líneas, re-envolviendo cada pedazo."""
    first, *body, last = code.split("\n")
    fence, info = FENCE.match(first).groups()
    indent = first[: first.index(fence)]
    lang = info.split()[0] if info.split() else ""
    opening, closing = f"{indent}{fence}{lang}", last
    room = max(1, chunk_size - len(opening) - len(closing) - 2)

    pieces: list[str] = []
    current: list[str] = []
    size = 0
    for line in body:
        for part in [line[i : i + room] for i in range(0, len(line), room)] or [""]:
            if current and size + 1 + len(part) > room:
                pieces.append("\n".join(current))
                current, size = [], 0
            size += len(part) + (1 if current else 0)
            current.append(part)
    if current:
        pieces.append("\n".join(current))

    return [_Block(f"{opening}\n{p}\n{closing}", is_code=True) for p in pieces]


def _pack(atoms: list[_Block], chunk_size: int, overlap: int) -> list[str]:
    """Acumula bloques hasta chunk_size, arrastrando la cola del chunk anterior."""
    chunks: list[str] = []
    current = ""
    prose = ""  # prosa al final de current: lo único que se puede arrastrar

    for atom in atoms:
        if current and len(current) + len(atom.sep) + len(atom.text) <= chunk_size:
            current += atom.sep + atom.text
        elif current:
            chunks.append(current)
            # La cola cuenta dentro del presupuesto: se acorta si no entra entera
            room = chunk_size - len(atom.sep) - len(atom.text)
            prose = _tail(prose, min(overlap, room))
            current = prose + atom.sep + atom.text if prose else atom.text
        else:
            current = atom.text

        if atom.is_code:
            prose = ""
        else:
            prose = prose + atom.sep + atom.text if prose else atom.text

    if current:
        chunks.append(current)
    return chunks


def _tail(text: str, size: int) -> str:
    """Últimos `size` caracteres, avanzando hasta después del primer espacio."""
    if size <= 0:
        return ""
    parts = text[-size:].split(None, 1)
    return parts[1] if len(parts) > 1 else ""

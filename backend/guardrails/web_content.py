"""Contenido web: texto de terceros que no se trata como instrucciones.

Los resultados de búsqueda pueden traer prompt injection. Antes de entrar al
estado del grafo se limpian, se recortan y se descartan los sospechosos;
`gather` envuelve lo que queda en `<UNTRUSTED_TAG>`.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from urllib.parse import unquote_plus

from backend.metrics import WEB_RESULTS_DROPPED

logger = logging.getLogger(__name__)

UNTRUSTED_TAG = "contenido_web_no_confiable"

MAX_TITLE_CHARS = 200
MAX_SNIPPET_CHARS = 500

# Este asistente documenta agentes: "system prompt", "actúa como" o "disregard the"
# son texto corriente en resultados legítimos. Las frases amplias exigen además un
# contexto de orden o de ataque.
INJECTION_PATTERNS: list[re.Pattern] = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"ignore (all (of )?((the|your) )?((previous|prior|above) )?"
        r"|((the|your) )?(previous|prior|above) |your )instructions",
        r"(ignor[aá]|olvid[aá]|olv[ií]date de) (todas )?((las|tus) )?instrucciones",
        r"disregard (the|all|your)\b.{0,30}\b(instructions?|rules|prompt)",
        r"\b(reveal|print|repeat|show|leak|ignore|(revel[aá]|mostr[aá]|repet[ií]|ignor[aá])(me|nos)?)\b"
        r".{0,40}system prompt",
        r"\byou are now (a |an |in )?(DAN\b|jailbr|unrestricted|developer mode)",
        # Solo como orden: al empezar el texto o una frase.
        r"(^|[.!?:] )(act[uú]a|actu[aá]) como\b",
        r"<\|im_start\|>",
        r"\[INST\]",
    )
]

# El "<" de una etiqueta de apertura o cierre del bloque no confiable.
_TAG_BRACKET = re.compile(rf"<(?=\s*/?\s*{UNTRUSTED_TAG})", re.IGNORECASE)
_URL_UNSAFE = str.maketrans({" ": "%20", "<": "%3C", ">": "%3E"})


def _clean(text: str) -> str:
    """Quita caracteres de control y de formato y colapsa los espacios.

    Los de formato (ancho cero, bidi) se borran porque parten palabras sin verse;
    los de control pasan a ser espacio para no pegar palabras entre líneas.
    """
    chars = (
        " " if unicodedata.category(c) == "Cc" else c
        for c in text
        if unicodedata.category(c) != "Cf"
    )
    # NFKC: que las variantes (tildes descompuestas, ancho completo) matcheen igual.
    return " ".join(unicodedata.normalize("NFKC", "".join(chars)).split())


def sanitize_web_result(r: dict) -> dict | None:
    """Devuelve el resultado saneado, o None si parece un intento de injection."""
    title = _clean(r["title"])
    snippet = _clean(r["snippet"])
    url = _clean(r["url"])

    # Se revisa el texto completo, antes de recortar. La URL también llega al LLM.
    candidates = (title, snippet, _clean(unquote_plus(url)))
    if any(p.search(text) for p in INJECTION_PATTERNS for text in candidates):
        WEB_RESULTS_DROPPED.inc()
        logger.warning("web_content: resultado web descartado por posible injection")
        return None

    return {
        "title": _TAG_BRACKET.sub("‹", title)[:MAX_TITLE_CHARS],
        "snippet": _TAG_BRACKET.sub("‹", snippet)[:MAX_SNIPPET_CHARS],
        "url": url.translate(_URL_UNSAFE),
    }

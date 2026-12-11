/** Quita el emoji inicial de las etiquetas de nodo del backend ("🛡️ Verificando pregunta"). */
export function cleanLabel(label: string) {
  return label.replace(/^[^\p{L}\p{N}]+/u, "").trim();
}

export function relativeTime(ts: number, now = Date.now()) {
  const min = Math.floor((now - ts) / 60000);
  if (min < 1) return "Ahora";
  if (min < 60) return `Hace ${min} min`;
  const h = Math.floor(min / 60);
  if (h < 24) return `Hace ${h} h`;
  const d = Math.floor(h / 24);
  return `Hace ${d} d`;
}

export const ROUTE_LABEL = { rag: "RAG", web: "Web", both: "Ambas" } as const;

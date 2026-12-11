import type { Citation } from "@/lib/types";
import { CitationCard } from "./CitationCard";

/** Lista de fuentes del mensaje del agente. 2 columnas en desktop, 1 en mobile. */
export function CitationPanel({ citations }: { citations: Citation[] }) {
  if (citations.length === 0) return null;
  return (
    <section aria-label="Fuentes" className="flex flex-col gap-2">
      <h3 className="text-xs font-medium text-text-muted">Fuentes</h3>
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        {citations.map((c) => (
          <CitationCard key={c.index} citation={c} />
        ))}
      </div>
    </section>
  );
}

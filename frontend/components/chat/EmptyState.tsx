import { Sparkles } from "lucide-react";

const SUGGESTIONS = [
  "¿Qué es StateGraph?",
  "Cómo usar pgvector con LangChain",
  "Última versión de LangGraph",
];

export function EmptyState({ onPick }: { onPick: (q: string) => void }) {
  return (
    <div className="mx-auto flex max-w-[560px] flex-col items-center gap-4 px-6 text-center">
      <div className="flex size-14 items-center justify-center rounded-lg bg-accent-subtle">
        {/* #818cf8 = trazo del logo en Figma (no es un token) */}
        <Sparkles className="size-6 text-[#818cf8]" aria-hidden />
      </div>
      <h2 className="text-xl font-semibold leading-7">¿Qué querés saber?</h2>
      <p className="text-text-secondary">
        Preguntá sobre la documentación técnica. El agente decide si busca en los docs, en la web o en ambos.
      </p>
      <div className="flex flex-wrap justify-center gap-2">
        {SUGGESTIONS.map((s) => (
          <button
            key={s}
            type="button"
            onClick={() => onPick(s)}
            className="rounded-full border border-border-default bg-bg-surface px-3 py-2 text-[13px] leading-5 text-text-secondary hover:border-border-strong hover:text-text-primary"
          >
            {s}
          </button>
        ))}
      </div>
    </div>
  );
}

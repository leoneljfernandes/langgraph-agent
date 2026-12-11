import { RouteBadge } from "@/components/chat/RouteBadge";

// Placeholder de F6.2: verifica que los tokens de Figma funcionan.
// F6.3 lo reemplaza por <ChatContainer />.
export default function Home() {
  return (
    <main className="flex min-h-dvh flex-col items-center justify-center gap-4 bg-bg-base p-6">
      <h1 className="text-xl font-semibold text-text-primary">LangGraph-Agent</h1>
      <p className="text-text-secondary">Scaffolding listo. Siguiente paso: componentes (F6.3).</p>
      <div className="flex gap-2">
        <RouteBadge route="rag" />
        <RouteBadge route="web" />
        <RouteBadge route="both" />
      </div>
    </main>
  );
}

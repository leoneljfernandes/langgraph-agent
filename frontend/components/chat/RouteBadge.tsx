import { cn } from "@/lib/utils";
import type { Route } from "@/lib/types";

const CONFIG: Record<Route, { label: string; dot: string; text: string }> = {
  rag: { label: "RAG", dot: "bg-route-rag", text: "text-route-rag" },
  web: { label: "Web", dot: "bg-route-web", text: "text-route-web" },
  both: { label: "Ambas", dot: "bg-route-both", text: "text-route-both" },
};

export function RouteBadge({ route, className }: { route: Route; className?: string }) {
  const c = CONFIG[route];
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 rounded-full border border-border-default bg-bg-elevated px-2 py-1 text-xs font-medium",
        c.text,
        className,
      )}
    >
      <span className={cn("size-1.5 rounded-full", c.dot)} />
      {c.label}
    </span>
  );
}

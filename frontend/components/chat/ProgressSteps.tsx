import { Check, LoaderCircle } from "lucide-react";
import type { ProgressItem } from "@/lib/types";
import { cn } from "@/lib/utils";

export function ProgressSteps({ steps }: { steps: ProgressItem[] }) {
  if (steps.length === 0) return null;
  return (
    <ul className="flex flex-col gap-1 py-1" aria-label="Progreso del agente">
      {steps.map((s) => (
        <li key={s.node} className="flex items-center gap-2 text-[13px] leading-5">
          {s.status === "running" ? (
            <LoaderCircle className="size-4 animate-spin text-accent-primary" aria-hidden />
          ) : (
            <Check className="size-4 text-route-rag" aria-hidden />
          )}
          <span className={cn(s.status === "running" ? "text-text-primary" : "text-text-muted")}>
            {s.label}
          </span>
        </li>
      ))}
    </ul>
  );
}

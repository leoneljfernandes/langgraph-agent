import { Trash2 } from "lucide-react";
import type { Session } from "@/lib/types";
import { relativeTime, ROUTE_LABEL } from "@/lib/format";
import { cn } from "@/lib/utils";

interface Props {
  session: Session;
  active: boolean;
  onSelect: () => void;
  onDelete: () => void;
}

export function SessionItem({ session, active, onSelect, onDelete }: Props) {
  return (
    <div className="group relative">
      <button
        type="button"
        onClick={onSelect}
        aria-current={active ? "true" : undefined}
        className={cn(
          "flex w-full flex-col rounded-md border px-3 py-2 pr-9 text-left transition-colors",
          active
            ? "border-border-default bg-bg-elevated text-text-primary"
            : "border-transparent text-text-secondary hover:bg-bg-elevated/60",
        )}
      >
        <span className="w-full truncate font-medium">{session.title}</span>
        <span className="text-xs font-medium text-text-muted">
          {relativeTime(session.updatedAt)}
          {session.lastRoute ? ` · ${ROUTE_LABEL[session.lastRoute]}` : ""}
        </span>
      </button>
      {/* Hermano del botón (no hijo): un <button> dentro de otro no es HTML válido */}
      <button
        type="button"
        onClick={onDelete}
        aria-label={`Borrar conversación: ${session.title}`}
        className="absolute right-2 top-1/2 -translate-y-1/2 rounded-sm p-1 text-text-muted opacity-0 transition-opacity hover:text-status-danger focus-visible:opacity-100 group-hover:opacity-100 max-lg:opacity-100"
      >
        <Trash2 className="size-4" aria-hidden />
      </button>
    </div>
  );
}

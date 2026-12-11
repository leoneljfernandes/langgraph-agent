import type { Session } from "@/lib/types";
import { relativeTime, ROUTE_LABEL } from "@/lib/format";
import { cn } from "@/lib/utils";

export function SessionItem({ session, active, onSelect }: { session: Session; active: boolean; onSelect: () => void }) {
  return (
    <button
      type="button"
      onClick={onSelect}
      aria-current={active ? "true" : undefined}
      className={cn(
        "flex w-full flex-col rounded-md border px-3 py-2 text-left transition-colors",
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
  );
}

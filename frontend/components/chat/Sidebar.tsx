import { Plus, Sparkles } from "lucide-react";
import type { Session } from "@/lib/types";
import { SessionItem } from "./SessionItem";

interface Props {
  sessions: Session[];
  activeId: string | null;
  onSelect: (id: string) => void;
  onNew: () => void;
  onDelete: (id: string) => void;
}

export function Sidebar({ sessions, activeId, onSelect, onNew, onDelete }: Props) {
  return (
    <aside className="flex h-full w-full flex-col gap-3 border-r border-border-default bg-bg-surface px-3 py-4">
      <div className="flex items-center gap-2">
        <Sparkles className="size-[22px] text-text-primary" aria-hidden />
        <span className="text-base font-semibold">LangGraph-Agent</span>
      </div>
      <button
        type="button"
        onClick={onNew}
        className="flex items-center justify-center gap-2 rounded-md bg-accent-primary px-3 py-2 font-medium text-accent-on hover:opacity-90"
      >
        <Plus className="size-4" aria-hidden />
        Nuevo chat
      </button>
      <p className="text-xs font-medium text-text-muted">Recientes</p>
      <nav aria-label="Historial" className="flex min-h-0 flex-1 flex-col gap-1 overflow-y-auto">
        {sessions.map((s) => (
          <SessionItem key={s.id} session={s} active={s.id === activeId} onSelect={() => onSelect(s.id)} onDelete={() => onDelete(s.id)} />
        ))}
      </nav>
    </aside>
  );
}

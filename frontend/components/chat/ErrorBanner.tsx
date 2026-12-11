import { RefreshCw, ShieldAlert, TriangleAlert, WifiOff } from "lucide-react";
import { cn } from "@/lib/utils";

export type ErrorKind = "guardrail" | "network" | "warning";

const KIND = {
  guardrail: { Icon: ShieldAlert, border: "border-status-warning", color: "text-status-warning", title: "Pregunta bloqueada" },
  network: { Icon: WifiOff, border: "border-status-danger", color: "text-status-danger", title: "No se pudo conectar" },
  warning: { Icon: TriangleAlert, border: "border-status-warning", color: "text-status-warning", title: "Posible afirmación no respaldada" },
} as const;

interface Props {
  kind: ErrorKind;
  message: string;
  title?: string;
  onRetry?: () => void;
}

export function ErrorBanner({ kind, message, title, onRetry }: Props) {
  const { Icon, border, color, title: defaultTitle } = KIND[kind];
  return (
    <div
      role={kind === "warning" ? "note" : "alert"}
      className={cn("flex w-full items-start gap-3 rounded-md border bg-bg-surface px-4 py-3", border)}
    >
      <Icon className={cn("mt-0.5 size-5 shrink-0", color)} aria-hidden />
      <div className="min-w-0 flex-1">
        <p className="font-medium">{title ?? defaultTitle}</p>
        <p className="text-[13px] leading-5 text-text-secondary">{message}</p>
      </div>
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="flex shrink-0 items-center gap-1 rounded-md border border-border-strong bg-bg-elevated px-3 py-2 text-[13px] hover:border-text-muted"
        >
          <RefreshCw className="size-3.5" aria-hidden />
          Reintentar
        </button>
      )}
    </div>
  );
}

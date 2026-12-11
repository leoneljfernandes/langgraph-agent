import ReactMarkdown from "react-markdown";
import { cn } from "@/lib/utils";

interface Props {
  role: "user" | "agent";
  content: string;
  /** Agente generando: muestra cursor al final del texto. */
  streaming?: boolean;
  /** Agente sin tokens todavía: muestra "Pensando…". */
  thinking?: boolean;
  className?: string;
}

export function MessageBubble({ role, content, streaming, thinking, className }: Props) {
  if (role === "user") {
    return (
      <div className="flex w-full justify-end">
        {/* Esquina superior derecha de 4px según Figma */}
        <div
          className={cn(
            "max-w-[480px] whitespace-pre-wrap break-words rounded-lg rounded-tr-[4px] bg-accent-primary px-4 py-3 text-accent-on",
            className,
          )}
        >
          {content}
        </div>
      </div>
    );
  }

  return (
    <div
      className={cn(
        "flex w-full flex-col gap-2 rounded-lg border border-border-default bg-bg-surface px-4 py-3",
        className,
      )}
    >
      <div className="flex items-center gap-2">
        <span className="size-5 rounded-full bg-accent-subtle" aria-hidden />
        <span className="text-xs font-medium text-text-secondary">Agente</span>
      </div>
      {thinking ? (
        <div className="flex items-center gap-2 text-[13px] leading-5 text-text-muted" role="status">
          <span className="flex gap-1" aria-hidden>
            <i className="size-2 animate-pulse rounded-full bg-text-muted" />
            <i className="size-2 animate-pulse rounded-full bg-text-muted opacity-60 [animation-delay:150ms]" />
            <i className="size-2 animate-pulse rounded-full bg-text-muted opacity-30 [animation-delay:300ms]" />
          </span>
          Pensando…
        </div>
      ) : (
        <div className="break-words text-text-primary">
          <ReactMarkdown
            components={{
              p: (p) => <p className="my-0 [&:not(:last-child)]:mb-3" {...p} />,
              strong: (p) => <strong className="font-semibold" {...p} />,
              ul: (p) => <ul className="my-2 list-disc pl-5" {...p} />,
              ol: (p) => <ol className="my-2 list-decimal pl-5" {...p} />,
              hr: () => <hr className="my-3 border-border-default" />,
              a: (p) => (
                <a className="text-accent-primary underline" target="_blank" rel="noreferrer" {...p} />
              ),
              code: (p) => (
                <code className="rounded-sm bg-bg-elevated px-1 font-mono text-[13px]" {...p} />
              ),
              pre: (p) => (
                <pre className="my-2 overflow-x-auto rounded-md bg-bg-elevated p-3 font-mono text-[13px] leading-5" {...p} />
              ),
            }}
          >
            {content}
          </ReactMarkdown>
          {streaming && (
            <span className="ml-0.5 inline-block h-4 w-[2px] animate-pulse bg-text-primary align-middle" aria-hidden />
          )}
        </div>
      )}
    </div>
  );
}

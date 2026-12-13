import type { Citation } from "@/lib/types";

export function CitationCard({ citation }: { citation: Citation }) {
  const { index, title, snippet, source_url, similarity } = citation;
  const isLink = /^https?:\/\//.test(source_url);
  const Tag = isLink ? "a" : "div";
  return (
    <Tag
      {...(isLink ? { href: source_url, target: "_blank", rel: "noreferrer" } : {})}
      className="flex w-full flex-col gap-2 rounded-md border border-border-default bg-bg-surface px-4 py-3 transition-colors hover:border-border-strong"
    >
      <div className="flex items-center gap-2">
        <span className="flex size-[22px] shrink-0 items-center justify-center rounded-sm bg-accent-subtle text-xs font-medium text-accent-primary">
          {index}
        </span>
        <span className="min-w-0 flex-1 truncate font-medium">{title}</span>
      </div>
      <p className="line-clamp-3 text-[13px] leading-5 text-text-secondary">{snippet}</p>
      <div className="flex items-center gap-2">
        <span className="min-w-0 flex-1 truncate font-mono text-[13px] leading-5 text-text-muted">
          {source_url.replace(/^https?:\/\//, "")}
        </span>
        {similarity == null ? (
          <span className="rounded-full bg-bg-elevated px-2 py-1 text-xs font-medium text-route-web">Web</span>
        ) : (
          <span className="rounded-full bg-bg-elevated px-2 py-1 text-xs font-medium text-route-rag" title="Similitud">
            {similarity.toFixed(2)}
          </span>
        )}
      </div>
    </Tag>
  );
}

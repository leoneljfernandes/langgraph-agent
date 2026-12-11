"use client";

import { useEffect, useRef } from "react";
import { inferRoute } from "@/lib/use-chat";
import type { ChatMessage, ProgressItem } from "@/lib/types";
import { CitationPanel } from "./CitationPanel";
import { ErrorBanner } from "./ErrorBanner";
import { MessageBubble } from "./MessageBubble";
import { ProgressSteps } from "./ProgressSteps";
import { RouteBadge } from "./RouteBadge";

interface Props {
  messages: ChatMessage[];
  progress: ProgressItem[];
  isStreaming: boolean;
  onRetry: () => void;
}

export function MessageList({ messages, progress, isStreaming, onRetry }: Props) {
  const scroller = useRef<HTMLDivElement>(null);
  const stick = useRef(true);

  // Autoscroll solo si el usuario no se alejó del final
  useEffect(() => {
    const el = scroller.current;
    if (el && stick.current) el.scrollTo({ top: el.scrollHeight });
  }, [messages, progress]);

  return (
    <div
      ref={scroller}
      onScroll={(e) => {
        const el = e.currentTarget;
        stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
      }}
      className="min-h-0 flex-1 overflow-y-auto"
    >
      <div className="mx-auto flex w-full max-w-[760px] flex-col gap-4 px-4 py-6 sm:px-6 sm:py-8" aria-live="polite">
        {messages.map((m, i) => {
          if (m.role === "user") return <MessageBubble key={m.id} role="user" content={m.content} />;

          const live = isStreaming && i === messages.length - 1;
          if (m.error) {
            return <ErrorBanner key={m.id} kind="network" title={m.error.kind === "server" ? "Error del servidor" : undefined} message={m.error.message} onRetry={onRetry} />;
          }
          if (m.blocked) return <ErrorBanner key={m.id} kind="guardrail" message={m.content} />;

          const route = live ? inferRoute(progress) : m.route;
          return (
            <div key={m.id} className="flex flex-col gap-2">
              {route && <RouteBadge route={route} className="self-start" />}
              {live && <ProgressSteps steps={progress} />}
              <MessageBubble role="agent" content={m.content} thinking={live && !m.content} streaming={live && !!m.content} />
              {!live && m.warning && <ErrorBanner kind="warning" message={m.warning} />}
              {!live && m.citations && <CitationPanel citations={m.citations} />}
            </div>
          );
        })}
      </div>
    </div>
  );
}

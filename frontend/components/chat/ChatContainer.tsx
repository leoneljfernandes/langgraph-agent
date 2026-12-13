"use client";

import { Menu, Plus } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { useChat } from "@/lib/use-chat";
import { cn } from "@/lib/utils";
import { ChatInput } from "./ChatInput";
import { EmptyState } from "./EmptyState";
import { MessageList } from "./MessageList";
import { Sidebar } from "./Sidebar";

export function ChatContainer() {
  const chat = useChat();
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [draft, setDraft] = useState("");
  const clearDraft = useCallback(() => setDraft(""), []);

  // Cerrar el drawer con Escape
  useEffect(() => {
    if (!drawerOpen) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setDrawerOpen(false);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [drawerOpen]);

  const sidebar = (
    <Sidebar
      sessions={chat.sessions}
      activeId={chat.activeId}
      onSelect={(id) => {
        chat.selectSession(id);
        setDrawerOpen(false);
      }}
      onDelete={chat.deleteSession}
      onNew={() => {
        chat.newChat();
        setDrawerOpen(false);
      }}
    />
  );

  return (
    <div className="flex h-dvh bg-bg-base">
      {/* Desktop: sidebar fijo de 280px */}
      <div className="hidden w-[280px] shrink-0 lg:block">{sidebar}</div>

      {/* Mobile: drawer de 300px sobre un scrim */}
      <div className={cn("fixed inset-0 z-40 lg:hidden", !drawerOpen && "pointer-events-none")} aria-hidden={!drawerOpen}>
        <div
          onClick={() => setDrawerOpen(false)}
          className={cn("absolute inset-0 bg-black/60 transition-opacity", drawerOpen ? "opacity-100" : "opacity-0")}
        />
        <div
          className={cn(
            "absolute inset-y-0 left-0 w-[300px] transition-transform",
            drawerOpen ? "translate-x-0" : "-translate-x-full",
          )}
        >
          {sidebar}
        </div>
      </div>

      <main className="flex min-w-0 flex-1 flex-col">
        <header className="flex items-center justify-between border-b border-border-default bg-bg-surface px-4 py-3 lg:hidden">
          <button type="button" aria-label="Abrir historial" onClick={() => setDrawerOpen(true)}>
            <Menu className="size-[22px]" />
          </button>
          <span className="text-base font-semibold">LangGraph-Agent</span>
          <button type="button" aria-label="Nuevo chat" onClick={chat.newChat}>
            <Plus className="size-[22px]" />
          </button>
        </header>

        {chat.messages.length === 0 ? (
          <div className="flex min-h-0 flex-1 items-center justify-center overflow-y-auto">
            <EmptyState onPick={setDraft} />
          </div>
        ) : (
          <MessageList
            messages={chat.messages}
            progress={chat.progress}
            isStreaming={chat.isStreaming}
            onRetry={chat.retry}
          />
        )}

        <div className="mx-auto w-full max-w-[760px] px-4 py-3 sm:px-6 sm:py-4">
          <ChatInput onSend={chat.send} onStop={chat.stop} disabled={chat.isStreaming} draft={draft} onDraftConsumed={clearDraft} />
        </div>
      </main>
    </div>
  );
}

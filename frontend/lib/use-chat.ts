"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, streamAsk } from "./api";
import { cleanLabel, stripWarningNote } from "./format";
import { deleteMessages, loadMessages, loadSessions, saveMessages, saveSessions } from "./sessions";
import type { ChatMessage, ProgressItem, Route, Session, StreamEvent } from "./types";

const uid = () => crypto.randomUUID();

/** El backend no manda la ruta hasta `done`; se infiere de qué tools arrancaron. */
export function inferRoute(progress: ProgressItem[]): Route | null {
  const rag = progress.some((p) => p.node === "rag_tool");
  const web = progress.some((p) => p.node === "web_search");
  return rag && web ? "both" : rag ? "rag" : web ? "web" : null;
}

function toError(e: unknown): NonNullable<ChatMessage["error"]> {
  if (e instanceof ApiError) {
    if (e.status === 422) return { kind: "server", message: "La pregunta no es válida (entre 10 y 2000 caracteres)." };
    if (e.status === 502) return { kind: "network", message: "No hay conexión con el backend. Revisá que esté corriendo." };
    return { kind: "server", message: `El servidor respondió con un error (${e.status}).` };
  }
  return { kind: "network", message: "No hay conexión con el servidor. Revisá tu red e intentá de nuevo." };
}

export function useChat() {
  const [sessions, setSessions] = useState<Session[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [progress, setProgress] = useState<ProgressItem[]>([]);
  const [isStreaming, setStreaming] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const hydrated = useRef(false);

  // Hidratar desde localStorage (solo cliente, evita mismatch SSR)
  useEffect(() => {
    const s = loadSessions();
    setSessions(s);
    if (s[0]) {
      setActiveId(s[0].id);
      setMessages(loadMessages(s[0].id));
    }
    hydrated.current = true;
  }, []);

  // Persistir mensajes al terminar de transmitir
  useEffect(() => {
    if (!hydrated.current || !activeId || isStreaming || messages.length === 0) return;
    saveMessages(activeId, messages);
  }, [messages, activeId, isStreaming]);

  const patchAgent = useCallback((id: string, patch: Partial<ChatMessage> | ((m: ChatMessage) => Partial<ChatMessage>)) => {
    setMessages((prev) =>
      prev.map((m) => (m.id === id ? { ...m, ...(typeof patch === "function" ? patch(m) : patch) } : m)),
    );
  }, []);

  const touchSession = useCallback((id: string, title: string, route?: Route | null) => {
    setSessions((prev) => {
      const existing = prev.find((s) => s.id === id);
      const next: Session = {
        id,
        title: existing?.title ?? (title.length > 48 ? `${title.slice(0, 48)}…` : title),
        updatedAt: Date.now(),
        lastRoute: route === undefined ? existing?.lastRoute : route,
      };
      const list = [next, ...prev.filter((s) => s.id !== id)];
      saveSessions(list);
      return list;
    });
  }, []);

  const run = useCallback(
    async (question: string, sessionId: string, agentId: string) => {
      const ac = new AbortController();
      abortRef.current = ac;
      setStreaming(true);
      setProgress([]);

      const onEvent = (e: StreamEvent) => {
        switch (e.event) {
          case "node_start":
            setProgress((p) =>
              p.some((x) => x.node === e.data.node)
                ? p
                : [...p, { node: e.data.node, label: cleanLabel(e.data.label), status: "running" }],
            );
            break;
          case "node_end":
            setProgress((p) => p.map((x) => (x.node === e.data.node ? { ...x, status: "done" } : x)));
            break;
          case "token":
            patchAgent(agentId, (m) => ({ content: m.content + e.data.text }));
            break;
          case "done": {
            const blocked = e.data.route == null;
            const warning = e.data.hallucination_warning ?? null;
            patchAgent(agentId, {
              content: warning ? stripWarningNote(e.data.response) : e.data.response,
              route: e.data.route,
              citations: e.data.citations,
              blocked,
              warning,
            });
            touchSession(sessionId, question, e.data.route);
            break;
          }
          case "error":
            patchAgent(agentId, { error: { kind: "server", message: e.data.message } });
            break;
        }
      };

      try {
        await streamAsk({ question, sessionId, signal: ac.signal, onEvent });
      } catch (err) {
        if ((err as Error).name === "AbortError") {
          // Detenida por el usuario: se conserva lo generado hasta ahora
          patchAgent(agentId, (m) => (m.content ? {} : { content: "_Generación detenida._" }));
        } else {
          patchAgent(agentId, { error: toError(err) });
        }
      } finally {
        setStreaming(false);
        setProgress([]);
        abortRef.current = null;
      }
    },
    [patchAgent, touchSession],
  );

  const send = useCallback(
    (question: string) => {
      if (isStreaming) return;
      const sessionId = activeId ?? uid();
      if (!activeId) setActiveId(sessionId);
      const agentId = uid();
      setMessages((prev) => [
        ...prev,
        { id: uid(), role: "user", content: question },
        { id: agentId, role: "agent", content: "" },
      ]);
      touchSession(sessionId, question);
      void run(question, sessionId, agentId);
    },
    [activeId, isStreaming, run, touchSession],
  );

  /** Reintenta la última pregunta: reemplaza la respuesta fallida. */
  const retry = useCallback(() => {
    if (isStreaming || !activeId) return;
    const lastUser = [...messages].reverse().find((m) => m.role === "user");
    if (!lastUser) return;
    const agentId = uid();
    setMessages((prev) => [...prev.slice(0, prev.length - 1), { id: agentId, role: "agent", content: "" }]);
    void run(lastUser.content, activeId, agentId);
  }, [activeId, isStreaming, messages, run]);

  const stop = useCallback(() => abortRef.current?.abort(), []);

  const newChat = useCallback(() => {
    abortRef.current?.abort();
    setActiveId(null);
    setMessages([]);
    setProgress([]);
  }, []);

  const selectSession = useCallback((id: string) => {
    abortRef.current?.abort();
    setActiveId(id);
    setMessages(loadMessages(id));
    setProgress([]);
  }, []);

  const deleteSession = useCallback(
    (id: string) => {
      deleteMessages(id);
      setSessions((prev) => {
        const next = prev.filter((s) => s.id !== id);
        saveSessions(next);
        return next;
      });
      if (id === activeId) newChat();
    },
    [activeId, newChat],
  );

  return { sessions, activeId, messages, progress, isStreaming, send, retry, stop, newChat, selectSession, deleteSession };
}

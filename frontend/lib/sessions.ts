import type { ChatMessage, Session } from "./types";

// Persistencia en localStorage (F6.4 puede migrarla al backend).
const INDEX_KEY = "langgraph-agent:sessions";
const msgKey = (id: string) => `langgraph-agent:messages:${id}`;

function read<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    return raw ? (JSON.parse(raw) as T) : fallback;
  } catch {
    return fallback;
  }
}

function write(key: string, value: unknown) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    /* cuota llena o modo privado: se ignora */
  }
}

export const loadSessions = () => read<Session[]>(INDEX_KEY, []).sort((a, b) => b.updatedAt - a.updatedAt);
export const saveSessions = (s: Session[]) => write(INDEX_KEY, s);
export const loadMessages = (id: string) => read<ChatMessage[]>(msgKey(id), []);
export const saveMessages = (id: string, m: ChatMessage[]) => write(msgKey(id), m);
export function deleteMessages(id: string) {
  try {
    localStorage.removeItem(msgKey(id));
  } catch {
    /* ignorar */
  }
}

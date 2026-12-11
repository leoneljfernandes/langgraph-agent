import type { StreamEvent } from "./types";

/**
 * Si NEXT_PUBLIC_API_URL está definida el navegador le pega directo al backend
 * (requiere CORS en FastAPI). Si no, usa el proxy de Next.js (app/api/chat/route.ts).
 */
const API_URL = process.env.NEXT_PUBLIC_API_URL;
const STREAM_ENDPOINT = API_URL ? `${API_URL}/api/ask/stream` : "/api/chat";

/** El backend exige entre 10 y 2000 caracteres (AskRequest.question). */
export const QUESTION_MIN = 10;
export const QUESTION_MAX = 2000;

export interface StreamParams {
  question: string;
  sessionId?: string;
  signal?: AbortSignal;
  onEvent: (e: StreamEvent) => void;
}

/**
 * POST + SSE: EventSource no soporta POST, así que se lee el body como stream
 * y se parsean los bloques "event: x\ndata: {...}\n\n".
 */
export async function streamAsk({ question, sessionId, signal, onEvent }: StreamParams) {
  const res = await fetch(STREAM_ENDPOINT, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify({ question, session_id: sessionId ?? null }),
    signal,
  });

  if (!res.ok || !res.body) {
    // 422 = validación (p. ej. pregunta de menos de 10 caracteres)
    throw new ApiError(res.status, await safeText(res));
  }

  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    let sep: number;
    while ((sep = buffer.indexOf("\n\n")) !== -1) {
      const block = buffer.slice(0, sep);
      buffer = buffer.slice(sep + 2);
      const parsed = parseBlock(block);
      if (parsed) onEvent(parsed);
    }
  }
}

function parseBlock(block: string): StreamEvent | null {
  let event = "";
  let data = "";
  for (const line of block.split("\n")) {
    if (line.startsWith("event:")) event = line.slice(6).trim();
    else if (line.startsWith("data:")) data += line.slice(5).trim();
  }
  if (!event || !data) return null;
  try {
    return { event, data: JSON.parse(data) } as StreamEvent;
  } catch {
    return null;
  }
}

async function safeText(res: Response) {
  try {
    return await res.text();
  } catch {
    return res.statusText;
  }
}

export class ApiError extends Error {
  status: number;
  body: string;

  constructor(status: number, body: string) {
    super(`API ${status}`);
    this.status = status;
    this.body = body;
  }
}

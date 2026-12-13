/** Tipos que reflejan el contrato de backend/main.py y backend/agent/stream.py. */

export type Route = "rag" | "web" | "both";

export interface Citation {
  index: number;
  title: string;
  source_url: string;
  snippet: string;
  /** null en fuentes web */
  similarity: number | null;
  kind?: "doc" | "web";
}

/** Eventos SSE de POST /api/ask/stream */
export type StreamEvent =
  | { event: "node_start"; data: { node: string; label: string } }
  | { event: "node_end"; data: { node: string; label: string } }
  | { event: "token"; data: { text: string } }
  | {
      event: "done";
      data: {
        response: string;
        /** null cuando el input guard bloqueó la pregunta */
        route: Route | null;
        citations: Citation[];
        chunks_count: number;
        /** Detalle de afirmación no respaldada (output guard), o null */
        hallucination_warning?: string | null;
        /** Traza de la corrida (hex de 32), o null sin tracing activo */
        trace_id?: string | null;
      };
    }
  | { event: "error"; data: { message: string } };

export interface ChatMessage {
  id: string;
  role: "user" | "agent";
  content: string;
  route?: Route | null;
  citations?: Citation[];
  /** true si la respuesta fue bloqueada por el input guard (done con route null) */
  blocked?: boolean;
  /** Detalle de posible alucinación detectada por el output guard */
  warning?: string | null;
  error?: { kind: "network" | "server"; message: string };
}

export interface Session {
  id: string;
  title: string;
  updatedAt: number;
  lastRoute?: Route | null;
}

/** Paso del grafo mostrado mientras el agente trabaja (node_start / node_end). */
export interface ProgressItem {
  node: string;
  label: string;
  status: "running" | "done";
}

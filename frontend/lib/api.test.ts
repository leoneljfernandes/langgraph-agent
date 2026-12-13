import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, streamAsk } from "./api";
import type { StreamEvent } from "./types";

const sse = (e: string, d: unknown) => `event: ${e}\ndata: ${JSON.stringify(d)}\n\n`;

/** Response con el body partido en chunks de `size` bytes (rompe eventos y UTF-8). */
function streamingResponse(text: string, size = 5, init: ResponseInit = {}) {
  const bytes = new TextEncoder().encode(text);
  const body = new ReadableStream<Uint8Array>({
    start(c) {
      for (let i = 0; i < bytes.length; i += size) c.enqueue(bytes.slice(i, i + size));
      c.close();
    },
  });
  return new Response(body, { status: 200, ...init });
}

async function collect(question = "¿Qué es StateGraph?") {
  const events: StreamEvent[] = [];
  await streamAsk({ question, sessionId: "s1", onEvent: (e) => events.push(e) });
  return events;
}

afterEach(() => vi.unstubAllGlobals());

describe("streamAsk", () => {
  it("parsea eventos aunque lleguen partidos a mitad de bloque y de carácter", async () => {
    const payload =
      sse("node_start", { node: "router", label: "🧠 Clasificando" }) +
      sse("token", { text: "Hola ñ " }) +
      sse("token", { text: "mundo" }) +
      sse("done", { response: "Hola ñ mundo", route: "rag", citations: [], chunks_count: 0 });
    vi.stubGlobal("fetch", vi.fn(async () => streamingResponse(payload)));

    const events = await collect();
    expect(events.map((e) => e.event)).toEqual(["node_start", "token", "token", "done"]);
    const text = events.flatMap((e) => (e.event === "token" ? [e.data.text] : [])).join("");
    expect(text).toBe("Hola ñ mundo");
  });

  it("entrega route null cuando el input guard bloquea", async () => {
    const payload = sse("done", { response: "Solo documentación.", route: null, citations: [], chunks_count: 0 });
    vi.stubGlobal("fetch", vi.fn(async () => streamingResponse(payload)));
    const last = (await collect()).at(-1);
    expect(last?.event === "done" && last.data.route).toBeNull();
  });

  it("envía question y session_id por POST", async () => {
    const fetchMock = vi.fn(async () => streamingResponse(sse("done", { response: "", route: "rag", citations: [] })));
    vi.stubGlobal("fetch", fetchMock);
    await collect("pregunta de prueba larga");
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/api/chat");
    expect(init.method).toBe("POST");
    expect(JSON.parse(init.body as string)).toEqual({ question: "pregunta de prueba larga", session_id: "s1" });
  });

  it("lanza ApiError con el status ante un 422", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response('{"detail":"short"}', { status: 422 })));
    await expect(collect("corta")).rejects.toMatchObject({ name: "Error", status: 422 });
    await expect(collect("corta")).rejects.toBeInstanceOf(ApiError);
  });

  it("ignora bloques malformados sin romper el stream", async () => {
    const payload = "event: token\ndata: {no-json\n\n" + sse("token", { text: "ok" });
    vi.stubGlobal("fetch", vi.fn(async () => streamingResponse(payload)));
    expect((await collect()).map((e) => e.event)).toEqual(["token"]);
  });

  it("propaga el fallo de red como TypeError (no ApiError)", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("fetch failed"); }));
    await expect(collect()).rejects.toBeInstanceOf(TypeError);
  });
});

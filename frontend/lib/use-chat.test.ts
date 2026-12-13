import { describe, expect, it } from "vitest";
import { inferRoute } from "./use-chat";
import type { ProgressItem } from "./types";

const step = (node: string): ProgressItem => ({ node, label: node, status: "running" });

describe("inferRoute", () => {
  it("deduce la ruta de las herramientas que arrancaron", () => {
    expect(inferRoute([step("input_guard"), step("router")])).toBeNull();
    expect(inferRoute([step("rag_tool")])).toBe("rag");
    expect(inferRoute([step("web_search")])).toBe("web");
    expect(inferRoute([step("rag_tool"), step("web_search")])).toBe("both");
  });
});

import { describe, expect, it } from "vitest";
import { cleanLabel, relativeTime, stripWarningNote } from "./format";

describe("cleanLabel", () => {
  it("quita el emoji inicial de las etiquetas del backend", () => {
    expect(cleanLabel("🛡️ Verificando pregunta")).toBe("Verificando pregunta");
    expect(cleanLabel("✍️ Generando respuesta")).toBe("Generando respuesta");
  });
  it("no toca etiquetas sin emoji", () => {
    expect(cleanLabel("Buscando")).toBe("Buscando");
  });
});

describe("relativeTime", () => {
  const now = 1_000_000_000_000;
  it.each([
    [30_000, "Ahora"],
    [5 * 60_000, "Hace 5 min"],
    [3 * 3_600_000, "Hace 3 h"],
    [2 * 86_400_000, "Hace 2 d"],
  ])("%i ms atrás → %s", (ago, expected) => {
    expect(relativeTime(now - ago, now)).toBe(expected);
  });
});

describe("stripWarningNote", () => {
  it("quita la nota genérica del output guard y conserva las fuentes", () => {
    const text =
      "Respuesta [1].\n\n---\n**Fuentes:**\n[1] A\n\n---\n⚠️ **Nota:** Se detectó una posible afirmación.\nVerificá.";
    expect(stripWarningNote(text)).toBe("Respuesta [1].\n\n---\n**Fuentes:**\n[1] A");
  });
  it("deja intacto un texto sin nota", () => {
    expect(stripWarningNote("Hola")).toBe("Hola");
  });
});

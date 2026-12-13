"use client";

import { ArrowUp, Square } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { QUESTION_MAX, QUESTION_MIN } from "@/lib/api";
import { cn } from "@/lib/utils";

interface Props {
  onSend: (text: string) => void;
  /** true mientras el stream está activo. */
  disabled?: boolean;
  /** Texto externo (p. ej. sugerencia elegida) para precargar el textarea. */
  draft?: string;
  onDraftConsumed?: () => void;
  /** Si se define y hay una respuesta en curso, el botón pasa a "Detener". */
  onStop?: () => void;
}

export function ChatInput({ onSend, disabled, draft, onDraftConsumed, onStop }: Props) {
  const [value, setValue] = useState("");
  const ref = useRef<HTMLTextAreaElement>(null);
  const trimmed = value.trim();
  const tooShort = trimmed.length > 0 && trimmed.length < QUESTION_MIN;
  const canSend = !disabled && trimmed.length >= QUESTION_MIN;

  useEffect(() => {
    if (draft) {
      setValue(draft);
      onDraftConsumed?.();
      ref.current?.focus();
    }
  }, [draft, onDraftConsumed]);

  // auto-grow hasta ~6 líneas
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 144)}px`;
  }, [value]);

  function submit() {
    if (!canSend) return;
    onSend(trimmed);
    setValue("");
  }

  return (
    <div className="flex w-full flex-col gap-2">
      <div
        className={cn(
          "flex items-end gap-3 rounded-lg border border-border-strong bg-bg-surface p-3 transition-colors focus-within:border-accent-primary",
          disabled && "[&>textarea]:opacity-60",
        )}
      >
        <textarea
          ref={ref}
          rows={1}
          value={value}
          maxLength={QUESTION_MAX}
          disabled={disabled}
          placeholder={disabled ? "Esperando respuesta…" : "Preguntá sobre la documentación…"}
          aria-label="Pregunta"
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              submit();
            }
          }}
          className="max-h-36 min-w-0 flex-1 resize-none bg-transparent leading-6 text-text-primary outline-none placeholder:text-text-muted"
        />
        {disabled && onStop ? (
          <button
            type="button"
            onClick={onStop}
            aria-label="Detener generación"
            className="flex size-9 shrink-0 items-center justify-center rounded-full bg-bg-elevated text-text-primary transition-colors hover:bg-border-strong"
          >
            <Square className="size-3.5 fill-current" aria-hidden />
          </button>
        ) : (
          <button
            type="button"
            onClick={submit}
            disabled={!canSend}
            aria-label="Enviar"
            className={cn(
              "flex size-9 shrink-0 items-center justify-center rounded-full transition-colors",
              canSend ? "bg-accent-primary text-accent-on hover:opacity-90" : "bg-bg-elevated text-text-muted",
            )}
          >
            <ArrowUp className="size-[18px]" aria-hidden />
          </button>
        )}
      </div>
      <p className={cn("text-xs font-medium", tooShort ? "text-status-warning" : "text-text-muted")}>
        {tooShort
          ? `Escribí al menos ${QUESTION_MIN} caracteres`
          : <><span className="hidden sm:inline">Enter para enviar · Shift+Enter para nueva línea · </span>mínimo {QUESTION_MIN} caracteres</>}
      </p>
    </div>
  );
}

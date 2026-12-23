import { useRef, useState } from "react";
import { GAME_URL } from "./config";

const IDEAS = ["How did the AI learn?", "What did Rayen do?", "What went wrong?"];
const PATIENCE = 90_000; // ms: the free server needs about a minute to wake up

interface Turn {
  question: string;
  answer?: string;
  problem?: string;
}

/** Asks our server (it keeps the key). While the server wakes up there is no proper answer yet: try again. */
async function ask(question: string, before: string[][]): Promise<string> {
  const end = Date.now() + PATIENCE;
  for (;;) {
    let reply: { answer?: string; detail?: unknown } | null = null;
    try {
      const response = await fetch(`${GAME_URL}/api/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, before }),
      });
      reply = await response.json();
    } catch {
      // still sleeping
    }
    if (reply?.answer) return reply.answer;
    if (typeof reply?.detail === "string") throw new Error(reply.detail);
    if (Date.now() > end) throw new Error("The assistant is not answering. Please try again in a minute.");
    await new Promise((r) => setTimeout(r, 4000));
  }
}

export function Ask() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  async function send(question: string) {
    question = question.trim();
    if (!question || busy) return;
    setBusy(true);
    setText("");
    const before = turns.filter((t) => t.answer).slice(-2).map((t) => [t.question, t.answer!]);
    setTurns((all) => [...all, { question }]);
    const result = await ask(question, before).then(
      (answer) => ({ question, answer }),
      (e: Error) => ({ question, problem: e.message }),
    );
    setTurns((all) => [...all.slice(0, -1), result]);
    setBusy(false);
    input.current?.focus({ preventScroll: true });
  }

  return (
    <section id="ask" className="ask">
      <h2>Ask about the project</h2>
      <p>An AI answers from a list of facts about this project. It can make mistakes.</p>
      <div className="chat">
        <div className="turns" aria-live="polite">
          {turns.map((t, i) => (
            <div key={i} className="turn">
              <p className="question">{t.question}</p>
              {t.answer && <p className="answer">{t.answer}</p>}
              {t.problem && <p className="answer problem">{t.problem}</p>}
              {!t.answer && !t.problem && <p className="answer waiting">Thinking… the first answer can take a minute.</p>}
            </div>
          ))}
        </div>
        {turns.length === 0 && (
          <div className="ideas">
            {IDEAS.map((idea) => (
              <button type="button" key={idea} onClick={() => send(idea)}>
                {idea}
              </button>
            ))}
          </div>
        )}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            send(text);
          }}
        >
          <input
            ref={input}
            value={text}
            onChange={(e) => setText(e.target.value)}
            maxLength={300}
            placeholder="Your question"
            aria-label="Your question"
          />
          <button type="submit" disabled={busy || !text.trim()}>
            Ask
          </button>
        </form>
      </div>
    </section>
  );
}

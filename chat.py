"""Chat with memory.  /good keep last answer for training   /fix correct it
                    /end review memory changes and quit    /quit just quit"""
import datetime, json
import memory

CHAT_URL = "http://127.0.0.1:8080/v1/chat/completions"
DATA = memory.ROOT / "data"

SYSTEM = """You are a private assistant running on the user's own computer.
Answer in the language the user writes in. Be direct and brief.
Use the notes only when they help. If two notes disagree, trust the newer one.
If neither the notes nor the chat contain a personal fact, say you don't know it."""

WRITER = """You maintain the user's long-term notes. Read the chat and propose changes.
Only save facts the user stated that will still matter in a month.
One fact per change, written as a full sentence that names the subject.
add: a new fact. update: replaces an existing note, so include what is still true.
delete: the user said it is no longer true or asked to forget it.
For update and delete, copy the note name exactly. Most chats need no changes."""

SCHEMA = {
    "type": "object", "required": ["changes"],
    "properties": {"changes": {"type": "array", "maxItems": 5, "items": {
        "type": "object", "required": ["action", "note", "text"],
        "properties": {
            "action": {"enum": ["add", "update", "delete"]},
            "note": {"type": "string"}, "text": {"type": "string"}}}}}}


def ask(messages, schema=None, temperature=0.6, max_tokens=700):
    body = {"messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    if schema:
        body["response_format"] = {"type": "json_schema",
                                   "json_schema": {"name": "out", "schema": schema}}
    return memory.post(CHAT_URL, body)["choices"][0]["message"]["content"]


def show(notes):
    return "\n".join(f"[{n}] {b.strip()[:500]}" for n, b in notes) or "(none)"


def prompt(db, history, question):
    """System prompt + core profile + relevant notes + recent turns + question."""
    core = memory.CORE.read_text(encoding="utf-8") if memory.CORE.exists() else ""
    system = (f"{SYSTEM}\nToday is {datetime.date.today():%A, %Y-%m-%d}.\n\n"
              f"About the user:\n{core[:2000]}\n\n"
              f"Notes:\n{show(memory.search(db, question))}")
    recent, room = [], 9000          # characters, so it fits an 8K context
    for i in range(len(history) - 2, -1, -2):
        room -= len(history[i]["content"]) + len(history[i + 1]["content"])
        if room < 0:
            break
        recent = history[i:i + 2] + recent
    return [{"role": "system", "content": system}, *recent,
            {"role": "user", "content": question}]


def save(messages, answer, kind):
    DATA.mkdir(exist_ok=True)
    row = {"kind": kind, "messages": [*messages, {"role": "assistant", "content": answer}]}
    with open(DATA / "train.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def review(db, history):
    """Propose memory changes, ask about each one, keep the result as training data."""
    if not history:
        return
    said = "\n".join(m["content"] for m in history if m["role"] == "user")
    near = memory.search(db, said, k=8)
    talk = "\n".join(f"{m['role']}: {m['content']}" for m in history)[-9000:]
    messages = [{"role": "system", "content": WRITER},
                {"role": "user", "content": f"Existing notes:\n{show(near)}\n\nChat:\n{talk}"}]
    try:
        changes = json.loads(ask(messages, SCHEMA, temperature=0))["changes"]
    except (json.JSONDecodeError, KeyError):
        return print("The model gave no usable proposal. Nothing was changed.")
    kept, names = [], {n for n, _ in near}
    for c in changes:
        if c["action"] != "add" and c["note"] not in names:
            print(f"skipped: it named a note that doesn't exist ({c['note']})")
            continue
        print(f"\n{c['action'].upper()} {c['note'] if c['action'] != 'add' else ''}\n  {c['text']}")
        answer = input("  save? [y]es [n]o [e]dit: ").strip().lower()
        if answer == "e" and c["action"] != "delete":
            c["text"] = input("  new text: ").strip() or c["text"]
            answer = "y"
        if answer == "y":
            memory.apply(c)
            kept.append(c)
    memory.sync(db)
    if input("\nIs this list now complete and right? Keep as training example? [y/n]: ") == "y":
        save(messages, json.dumps({"changes": kept}, ensure_ascii=False), "memory")


def main():
    db = memory.connect()
    memory.sync(db)
    history, sent = [], None
    print(__doc__)
    while True:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if not text:
            continue
        if text == "/quit":
            return
        if text == "/end":
            return review(db, history)
        if text in ("/good", "/fix"):
            if not sent:
                print("Ask something first.")
                continue
            if text == "/fix":
                better = input("better answer> ").strip()
                if not better:
                    continue
                history[-1]["content"] = better
            save(sent, history[-1]["content"], "chat")
            print("saved to data/train.jsonl")
            sent = None
            continue
        sent = prompt(db, history, text)
        answer = ask(sent)
        print(f"\n{answer}")
        history += [{"role": "user", "content": text},
                    {"role": "assistant", "content": answer}]


if __name__ == "__main__":
    main()

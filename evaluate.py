"""python evaluate.py run base        answer every test with the running server
python evaluate.py compare base v1  blind side-by-side: you pick, then see who won"""
import json, random, sys
import chat, memory

TESTS = memory.ROOT / "tests.jsonl"
RUNS = memory.ROOT / "runs"


def run(name):
    db = memory.connect()
    memory.sync(db)
    RUNS.mkdir(exist_ok=True)
    out, passed, checked = [], 0, 0
    for line in TESTS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        t = json.loads(line)
        a = chat.ask(chat.prompt(db, [], t["q"]), temperature=0)
        low, ok = a.lower(), None
        if t.get("must") or t.get("must_not"):
            ok = (all(w.lower() in low for w in t.get("must", []))
                    and not any(w.lower() in low for w in t.get("must_not", [])))
            checked += 1
            passed += ok
        print({True: "pass", False: "FAIL", None: "  - "}[ok], t["q"][:70])
        out.append({"q": t["q"], "a": a, "ok": ok})
    (RUNS / f"{name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{name}: {passed}/{checked} automatic checks passed")


def compare(a, b):
    left, right = (json.loads((RUNS / f"{n}.json").read_text(encoding="utf-8")) for n in (a, b))
    other, wins = {r["q"]: r for r in right}, {a: 0, b: 0, "tie": 0}
    for r in left:
        if r["q"] not in other:
            continue
        pair = [(a, r["a"]), (b, other[r["q"]]["a"])]
        random.shuffle(pair)
        print(f"\n{'=' * 60}\n{r['q']}\n\n[1] {pair[0][1]}\n\n[2] {pair[1][1]}")
        pick = input("\nbetter? 1 / 2 / enter for tie: ").strip()
        wins[pair[int(pick) - 1][0] if pick in ("1", "2") else "tie"] += 1
    print("\n", wins)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "run":
        run(sys.argv[2])
    elif len(sys.argv) == 4 and sys.argv[1] == "compare":
        compare(*sys.argv[2:])
    else:
        print(__doc__)

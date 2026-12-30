"""Memory: Markdown notes are the truth. index.db is a cache you can delete."""
import datetime, hashlib, json, re, sqlite3, unicodedata, urllib.request
from pathlib import Path
import sqlite_vec

ROOT = Path(__file__).parent
CORE = ROOT / "memory/core.md"
NOTES = ROOT / "memory/notes"
TRASH = ROOT / "memory/trash"
EMBED_URL = "http://127.0.0.1:8081/v1/embeddings"
TASK = "Given a chat message, retrieve personal notes that help answer it"


def post(url, body):
    req = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


def embed(text, query=False):
    # Qwen3-Embedding wants an instruction on queries, never on documents.
    if query:
        text = f"Instruct: {TASK}\nQuery:{text}"
    return post(EMBED_URL, {"input": text})["data"][0]["embedding"]


def connect():
    db = sqlite3.connect(ROOT / "index.db")
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.enable_load_extension(False)
    db.executescript("""
        create table if not exists notes(
        id integer primary key, name text unique, hash text, body text);
        create virtual table if not exists fts using fts5(
        body, tokenize = "unicode61 remove_diacritics 2");
        create virtual table if not exists vec using vec0(
        emb float[1024] distance_metric=cosine);
    """)
    return db


def sync(db):
    """Make the index match the folder. Only changed notes are re-embedded."""
    files = {p.stem: p.read_text(encoding="utf-8") for p in NOTES.glob("*.md")}
    known = {n: (i, h) for i, n, h in db.execute("select id, name, hash from notes")}
    for name, (i, h) in known.items():
        if name not in files or digest(files[name]) != h:
            for table, key in (("notes", "id"), ("fts", "rowid"), ("vec", "rowid")):
                db.execute(f"delete from {table} where {key} = ?", (i,))
    for name, body in files.items():
        if name in known and digest(body) == known[name][1]:
            continue
        i = db.execute("insert into notes(name, hash, body) values(?,?,?)",
                        (name, digest(body), body)).lastrowid
        db.execute("insert into fts(rowid, body) values(?,?)", (i, body))
        db.execute("insert into vec(rowid, emb) values(?,?)",
                    (i, sqlite_vec.serialize_float32(embed(body))))
    db.commit()


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def search(db, text, k=4, pool=20):
    """Keyword and meaning search, merged with reciprocal rank fusion."""
    words = list(dict.fromkeys(re.findall(r"\w{3,}", text.lower())))[:40]
    by_word = []
    if words:
        match = " OR ".join(f'"{w}"' for w in words)
        by_word = [r[0] for r in db.execute(
            "select rowid from fts where fts match ? order by rank limit ?",
            (match, pool))]
    by_meaning = [r[0] for r in db.execute(
        "select rowid from vec where emb match ? and k = ? order by distance",
        (sqlite_vec.serialize_float32(embed(text[:2000], query=True)), pool))]
    score = {}
    for ranking in (by_word, by_meaning):
        for rank, i in enumerate(ranking, 1):
            score[i] = score.get(i, 0) + 1 / (60 + rank)
    best = sorted(score, key=score.get, reverse=True)[:k]
    return [db.execute("select name, body from notes where id = ?", (i,)).fetchone()
            for i in best]


def apply(change):
    """Write one approved change. Deleted and replaced notes go to the trash."""
    NOTES.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now()
    if change["action"] == "add":
        path = NOTES / f"{now:%Y-%m-%d}-{slug(change['text'])}.md"
        n = 2
        while path.exists():
            path = path.with_name(f"{path.stem}-{n}.md")
            n += 1
    else:
        path = NOTES / f"{slug(change['note'], 200)}.md"
        if not path.exists():
            raise ValueError(f"no note called {change['note']}")
        TRASH.mkdir(parents=True, exist_ok=True)
        (TRASH / f"{now:%Y%m%d-%H%M%S-%f}-{path.name}").write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    if change["action"] == "delete":
        path.unlink()
    else:
        path.write_text(f"{change['text'].strip()}\n(saved {now:%Y-%m-%d})\n", encoding="utf-8")
    return path.stem


def slug(text, size=40):
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", plain.lower())[:size].strip("-") or "note"

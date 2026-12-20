"""Durable chat and job history. Financial evidence remains in the RAG index."""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class ChatStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as con:
            con.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS chats (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL,
                    created TEXT NOT NULL, updated TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    id TEXT UNIQUE NOT NULL,
                    chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
                    role TEXT NOT NULL, content TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'complete',
                    progress TEXT NOT NULL DEFAULT '',
                    standalone TEXT NOT NULL DEFAULT '',
                    payload TEXT NOT NULL DEFAULT '{}',
                    created TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS by_chat ON messages(chat_id, seq);
                CREATE INDEX IF NOT EXISTS by_status ON messages(status, seq);
                CREATE INDEX IF NOT EXISTS by_updated ON chats(updated DESC, id);
            """)

    @contextmanager
    def connection(self):
        con = sqlite3.connect(self.path, timeout=15)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys=ON")
        try:
            with con:
                yield con
        finally:
            con.close()

    def create(self):
        chat_id, time = uuid4().hex, now()
        with self.connection() as con:
            con.execute("INSERT INTO chats VALUES (?, 'New conversation', ?, ?)",
                        (chat_id, time, time))
        return self.get_chat(chat_id)

    def get_chat(self, chat_id):
        with self.connection() as con:
            row = con.execute("SELECT * FROM chats WHERE id=?", (chat_id,)).fetchone()
        return dict(row) if row else None

    def list_chats(self, search="", offset=0, limit=50):
        # LIKE wildcards are escaped; search is local and never sent to the model.
        term = search.replace("!", "!!").replace("%", "!%").replace("_", "!_")
        with self.connection() as con:
            rows = con.execute("""
                SELECT * FROM chats WHERE title LIKE ? ESCAPE '!'
                ORDER BY updated DESC,id LIMIT ? OFFSET ?
                """, (f"%{term}%", limit, offset)).fetchall()
        return [dict(row) for row in rows]

    def rename(self, chat_id, title):
        with self.connection() as con:
            return bool(con.execute("UPDATE chats SET title=? WHERE id=?",
                                    (title, chat_id)).rowcount)

    def delete(self, chat_id):
        with self.connection() as con:
            con.execute("BEGIN IMMEDIATE")
            ids = [row[0] for row in con.execute("SELECT id FROM messages WHERE chat_id=? AND role='assistant'", (chat_id,))]
            deleted = bool(con.execute("DELETE FROM chats WHERE id=?", (chat_id,)).rowcount)
            return ids if deleted else None

    def enqueue(self, chat_id, question, settings):
        """Create a user/assistant pair atomically; one active turn per chat."""
        with self.connection() as con:
            con.execute("BEGIN IMMEDIATE")
            chat = con.execute("SELECT title FROM chats WHERE id=?", (chat_id,)).fetchone()
            if not chat:
                raise LookupError("Conversation not found.")
            if con.execute("SELECT 1 FROM messages WHERE chat_id=? AND status IN ('queued','running')",
                           (chat_id,)).fetchone():
                raise ValueError("This conversation already has an answer in progress.")
            time = now()
            user_id, assistant_id = uuid4().hex, uuid4().hex
            con.execute("""INSERT INTO messages(id,chat_id,role,content,created)
                        VALUES (?,?,'user',?,?)""", (user_id, chat_id, question, time))
            con.execute("""INSERT INTO messages(id,chat_id,role,status,progress,payload,created)
                        VALUES (?,?,'assistant','queued','Waiting for local model',?,?)""",
                        (assistant_id, chat_id, json.dumps({"settings": settings}), time))
            title = chat["title"]
            if title == "New conversation":
                title = " ".join(question.split())[:75]
            con.execute("UPDATE chats SET title=?,updated=? WHERE id=?", (title,time,chat_id))
        return assistant_id

    @staticmethod
    def decode(row):
        result = dict(row)
        result["payload"] = json.loads(result["payload"])
        return result

    def messages(self, chat_id, before=None, limit=60):
        with self.connection() as con:
            rows = con.execute("""SELECT * FROM messages WHERE chat_id=? AND seq<?
                ORDER BY seq DESC LIMIT ?""", (chat_id, before or 2**63-1, limit)).fetchall()
        return [self.decode(row) for row in reversed(rows)]

    def message(self, message_id):
        with self.connection() as con:
            row = con.execute("SELECT * FROM messages WHERE id=?", (message_id,)).fetchone()
        return self.decode(row) if row else None

    def previous_user(self, job):
        with self.connection() as con:
            row = con.execute("""SELECT * FROM messages WHERE chat_id=? AND seq<? AND role='user'
                ORDER BY seq DESC LIMIT 1""", (job["chat_id"], job["seq"])).fetchone()
        return self.decode(row) if row else None

    def relevant_history(self, chat_id, before, question):
        """Recent turns plus matching older user questions, bounded for local models."""
        import re
        recent = self.messages(chat_id, before=before, limit=12)
        if len(recent) < 12:
            return recent
        terms = sorted({word.lower() for word in re.findall(r"[\w-]{3,}", question)
                        if word.lower() not in {"the","and","what","how","for","show","with","that",
                                                "this","same","about","please","from"}}, key=len, reverse=True)[:8]
        if not terms:
            return recent
        # Older matching questions are useful for topic switches, not financial facts.
        clause = " OR ".join("instr(lower(content),?)>0" for _ in terms)
        with self.connection() as con:
            rows = con.execute(f"""SELECT * FROM messages WHERE chat_id=? AND seq<? AND role='user'
                AND ({clause}) ORDER BY seq DESC LIMIT 3""",
                (chat_id, recent[0]["seq"], *terms)).fetchall()
            older = []
            for row in reversed(rows):
                older.append(self.decode(row))
                answer = con.execute("""SELECT * FROM messages WHERE chat_id=? AND seq=? AND role='assistant'""",
                                     (chat_id,row["seq"]+1)).fetchone()
                if answer and answer["seq"] < recent[0]["seq"]:
                    older.append(self.decode(answer))
        return older + recent

    def recover_interrupted(self):
        with self.connection() as con:
            con.execute("""UPDATE messages SET status='error', progress='',
                content='The server stopped during this answer. Please send the question again.'
                WHERE status='running'""")

    def claim(self):
        with self.connection() as con:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute("SELECT * FROM messages WHERE status='queued' ORDER BY seq LIMIT 1").fetchone()
            if not row:
                return None
            con.execute("UPDATE messages SET status='running',progress=? WHERE seq=?",
                        ("Preparing query", row["seq"]))
        return self.decode(row)

    def progress(self, message_id, value):
        with self.connection() as con:
            con.execute("UPDATE messages SET progress=? WHERE id=? AND status='running'",
                        (str(value)[:350], message_id))

    def finish(self, message_id, content, payload, standalone="", status="complete"):
        with self.connection() as con:
            return bool(con.execute("""UPDATE messages SET content=?,payload=?,standalone=?,
                status=?,progress='' WHERE id=? AND status='running'""",
                (content, json.dumps(payload, ensure_ascii=False, allow_nan=False), standalone,
                 status, message_id)).rowcount)

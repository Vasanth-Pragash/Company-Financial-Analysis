"""Versioned, portable chat backups. Never extract untrusted filesystem paths."""
import io
import json
import math
import re
import sqlite3
import zipfile
from contextlib import closing
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from .storage import now


FORMAT = "company-financial-analysis-chat-backup"
VERSION = 1
MAX_ARCHIVE_BYTES = 128 * 1024 * 1024
MAX_EXPANDED_BYTES = 256 * 1024 * 1024
MAX_MANIFEST_BYTES = 64 * 1024 * 1024
MAX_WORKBOOK_BYTES = 64 * 1024 * 1024
ID = re.compile(r"[0-9a-f]{32}")
DIGEST = re.compile(r"[0-9a-f]{64}")
WORKBOOK = re.compile(r"workbooks/[0-9a-f]{32}\.xlsx")


class BackupError(ValueError):
    """A user-readable invalid or oversized backup error."""


def snapshot(store, chat_id=None):
    """One SQLite read transaction, independent of pagination or active jobs."""
    with store.connection() as con:
        con.execute("BEGIN")
        query = "SELECT * FROM chats"
        where = " WHERE id=?" if chat_id else ""
        rows = con.execute(query + where + " ORDER BY updated DESC,id", (chat_id,) if chat_id else ()).fetchall()
        if chat_id and not rows:
            raise LookupError("Conversation not found.")
        result = []
        for row in rows:
            chat = dict(row)
            messages = con.execute("SELECT * FROM messages WHERE chat_id=? ORDER BY seq", (chat["id"],))
            chat["messages"] = [store.decode(message) for message in messages]
            result.append(chat)
    return result


def interrupted(message):
    """Restored backups are historical data, never automatically runnable jobs."""
    if message["status"] in {"queued", "running"}:
        message["status"] = "error"
        message["content"] = "This answer was unfinished when the backup was created. Please send the question again."
        message["progress"] = ""
        message["payload"] = {}
    return message


def make_backup(store, data_dir, chat_id=None):
    chats = snapshot(store, chat_id)
    warnings = []
    output = io.BytesIO()
    total = 0
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for chat in chats:
            for message in chat["messages"]:
                interrupted(message)
                payload = message["payload"]
                if not payload.get("download"):
                    continue
                filename = message["id"] + ".xlsx"
                path = Path(data_dir) / "exports" / filename
                try:
                    with path.open("rb") as file:
                        content = file.read(MAX_WORKBOOK_BYTES + 1)
                except FileNotFoundError:
                    payload["download"] = False
                    warnings.append(f"A workbook from {chat['title']} was unavailable at export.")
                    continue
                total += len(content)
                if len(content) > MAX_WORKBOOK_BYTES or total > MAX_EXPANDED_BYTES:
                    raise BackupError("Backup contains too much workbook data. Export individual conversations instead.")
                archive.writestr("workbooks/" + filename, content, compress_type=zipfile.ZIP_STORED)
        manifest = json.dumps({"format": FORMAT, "version": VERSION, "exported_at": now(),
                               "chats": chats, "warnings": warnings}, ensure_ascii=False, allow_nan=False).encode("utf-8")
        if len(manifest) > MAX_MANIFEST_BYTES or total + len(manifest) > MAX_EXPANDED_BYTES:
            raise BackupError("Backup is too large. Export individual conversations instead.")
        archive.writestr("manifest.json", manifest)
    if output.tell() > MAX_ARCHIVE_BYTES:
        raise BackupError("Backup exceeds the 128 MiB archive limit. Export individual conversations instead.")
    return output.getvalue()


def require(condition, explanation):
    if not condition:
        raise BackupError(explanation)


def valid_text(value, limit):
    return (isinstance(value, str) and len(value) <= limit
            and not re.search(r"[\x00\ud800-\udfff]", value))


def valid_date(value):
    if not valid_text(value, 64):
        return False
    try:
        return datetime.fromisoformat(value).tzinfo is not None
    except ValueError:
        return False


def valid_id(value):
    return isinstance(value, str) and ID.fullmatch(value) is not None


def validate_chart(chart):
    require(isinstance(chart, dict), "Invalid chart in backup.")
    require(all(valid_text(chart.get(key), 500) for key in ("title", "unit", "scope"))
            and chart.get("type") in ("line", "bar"), "Invalid chart properties.")
    periods, series = chart.get("periods"), chart.get("series")
    require(isinstance(periods, list) and 0 < len(periods) <= 1000
            and all(valid_text(period, 500) for period in periods), "Invalid chart periods.")
    require(isinstance(series, list) and 0 < len(series) <= 200 and len(series) * len(periods) <= 50000,
            "Invalid or oversized chart series.")
    for item in series:
        require(isinstance(item, dict) and valid_text(item.get("name"), 500), "Invalid chart series name.")
        values = item.get("values")
        require(isinstance(values, list) and len(values) == len(periods), "Invalid chart values.")
        require(all(value is None or (type(value) in (int, float) and abs(value) <= 1e100 and math.isfinite(value))
                    for value in values), "Chart values must be finite numbers or null.")
        if "notes" in item:
            require(isinstance(item["notes"], list) and len(item["notes"]) == len(periods)
                    and all(valid_text(note, 20000) for note in item["notes"]), "Invalid chart notes.")
    require(any(value is not None for item in series for value in item["values"]), "Chart has no observations.")


def validate_payload(payload):
    require(isinstance(payload, dict), "Invalid message data.")
    for flag in ("download", "visual_request"):
        require(flag not in payload or type(payload[flag]) is bool, "Invalid message flag.")
    charts, sources = payload.get("charts", []), payload.get("sources", [])
    require(isinstance(charts, list) and len(charts) <= 1000, "Invalid chart collection.")
    for chart in charts:
        validate_chart(chart)
    require(isinstance(sources, list) and len(sources) <= 10000, "Invalid citation collection.")
    for source in sources:
        require(isinstance(source, dict) and all(valid_text(source.get(key), 4000) for key in ("company", "file", "location")),
                "Invalid citation in backup.")
        require(isinstance(source.get("digest"), str) and DIGEST.fullmatch(source["digest"])
                and type(source.get("preview")) is bool, "Invalid citation identity.")
    require("settings" not in payload or isinstance(payload["settings"], dict), "Invalid query settings.")


def read_backup(content):
    """Validate the complete archive before writing even one conversation."""
    require(len(content) <= MAX_ARCHIVE_BYTES, "Backup exceeds the 128 MiB archive limit.")
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            entries = archive.infolist()
            names = {entry.filename for entry in entries}
            require(len(entries) == len(names) and "manifest.json" in names, "Invalid backup archive structure.")
            require(len(entries) <= 100001 and sum(entry.file_size for entry in entries) <= MAX_EXPANDED_BYTES,
                    "Backup expands beyond the 256 MiB safety limit.")
            for entry in entries:
                limit = MAX_MANIFEST_BYTES if entry.filename == "manifest.json" else MAX_WORKBOOK_BYTES
                require((entry.filename == "manifest.json" or WORKBOOK.fullmatch(entry.filename))
                        and not entry.flag_bits & 1 and entry.file_size <= limit,
                        "Backup contains an unsupported or oversized archive member.")
            def invalid_constant(_):
                raise BackupError("Non-finite numbers are not allowed in backups.")
            manifest = json.loads(archive.read("manifest.json"), parse_constant=invalid_constant)
            # JSON may decode a very large exponent as infinity even without
            # the literal NaN/Infinity tokens. Reject it before the write phase.
            json.dumps(manifest, allow_nan=False)
            expected = validate_manifest(manifest)
            require(names == expected | {"manifest.json"}, "Workbook files do not match the backup manifest.")
            workbooks = {}
            for name in expected:
                data = archive.read(name)
                # Generated files are Office Open XML workbooks, not arbitrary attachments.
                with zipfile.ZipFile(io.BytesIO(data)) as workbook:
                    parts = workbook.namelist()
                    require("[Content_Types].xml" in parts and "xl/workbook.xml" in parts
                            and not any("vbaproject" in part.lower() for part in parts), "Invalid Excel workbook in backup.")
                workbooks[name] = data
            return manifest, workbooks
    except BackupError:
        raise
    except (zipfile.BadZipFile, ValueError, KeyError, TypeError, RuntimeError, OverflowError, RecursionError, OSError) as error:
        raise BackupError("Not a valid Company Financial Analysis backup archive.") from error


def validate_manifest(manifest):
    require(isinstance(manifest, dict) and manifest.get("format") == FORMAT
            and type(manifest.get("version")) is int and manifest["version"] == VERSION,
            "Unsupported backup format or version.")
    chats = manifest.get("chats")
    require(isinstance(chats, list) and len(chats) <= 100000, "Invalid conversation collection.")
    warnings = manifest.get("warnings", [])
    require(isinstance(warnings, list) and all(valid_text(warning, 1000) for warning in warnings), "Invalid backup warnings.")
    seen, workbooks = set(), set()
    for chat in chats:
        require(isinstance(chat, dict) and valid_id(chat.get("id")) and chat["id"] not in seen,
                "Invalid or duplicate conversation identifier.")
        seen.add(chat["id"])
        require(valid_text(chat.get("title"), 100) and bool(chat["title"].strip())
                and valid_date(chat.get("created")) and valid_date(chat.get("updated")), "Invalid conversation metadata.")
        messages = chat.get("messages")
        require(isinstance(messages, list) and len(messages) % 2 == 0, "Conversation has incomplete message pairs.")
        for index, message in enumerate(messages):
            require(isinstance(message, dict) and valid_id(message.get("id")) and message["id"] not in seen,
                    "Invalid or duplicate message identifier.")
            seen.add(message["id"])
            role = "user" if index % 2 == 0 else "assistant"
            require(message.get("role") == role and message.get("chat_id") == chat["id"]
                    and message.get("status") in ({"complete"} if role == "user" else {"complete", "error", "queued", "running"})
                    and valid_date(message.get("created")), "Invalid message order or metadata.")
            require(all(valid_text(message.get(key), MAX_MANIFEST_BYTES) for key in ("content", "standalone", "progress")),
                    "Invalid message text.")
            validate_payload(message.get("payload"))
            if message["payload"].get("download"):
                require(role == "assistant" and message["status"] == "complete", "Invalid workbook association.")
                workbooks.add(f"workbooks/{message['id']}.xlsx")
    return workbooks


def rebind_sources(manifest, db):
    """Relink previews only to the exact same indexed source edition; retain citations otherwise."""
    sources = [source for chat in manifest["chats"] for message in chat["messages"]
               for source in message["payload"].get("sources", [])]
    index = {}
    if sources and Path(db).is_file():
        try:
            with closing(sqlite3.connect(Path(db).resolve().as_uri() + "?mode=ro", uri=True)) as con:
                identities = {tuple(source[key] for key in ("company", "file", "location", "digest")) for source in sources}
                for identity in identities:
                    match = con.execute("""SELECT p.id,f.path FROM pages p JOIN active_files f ON p.file_id=f.id
                        WHERE f.company=? AND f.source=? AND p.location=? AND f.digest=?""",identity).fetchone()
                    if match:
                        index[identity] = match
        except sqlite3.Error:
            # A missing/different index must not prevent restoration of chats.
            index = {}
    unavailable = 0
    for source in sources:
        match = index.get(tuple(source[key] for key in ("company", "file", "location", "digest")))
        can_preview = bool(match and Path(match[1]).is_file()
                           and Path(match[1]).suffix.lower() in {".pdf", ".ppt", ".pptx"})
        if source["preview"] and not can_preview:
            unavailable += 1
        source["page_id"] = match[0] if match else None
        source["preview"] = can_preview
    return unavailable


def restore_backup(store, data_dir, db, content):
    manifest, workbooks = read_backup(content)
    unavailable = rebind_sources(manifest, db)
    created_files, chat_ids = [], []
    exports = Path(data_dir) / "exports"
    count = 0
    try:
        # New IDs prevent overwrite of chats, messages and workbook downloads.
        # Commit all new conversations together; remove newly written files on rollback.
        with store.connection() as con:
            con.execute("BEGIN IMMEDIATE")
            for chat in manifest["chats"]:
                chat_id = uuid4().hex
                con.execute("INSERT INTO chats VALUES (?,?,?,?)", (chat_id, chat["title"], chat["created"], chat["updated"]))
                chat_ids.append(chat_id)
                for message in chat["messages"]:
                    interrupted(message)
                    message_id = uuid4().hex
                    workbook = workbooks.get(f"workbooks/{message['id']}.xlsx")
                    if workbook is not None:
                        exports.mkdir(parents=True, exist_ok=True)
                        path = exports / (message_id + ".xlsx")
                        with path.open("xb") as file:
                            created_files.append(path)
                            file.write(workbook)
                    con.execute("""INSERT INTO messages(id,chat_id,role,content,status,progress,standalone,payload,created)
                        VALUES (?,?,?,?,?,'',?,?,?)""", (message_id, chat_id, message["role"], message["content"],
                        message["status"], message["standalone"], json.dumps(message["payload"], allow_nan=False), message["created"]))
                    count += 1
    except Exception:
        for path in created_files:
            path.unlink(missing_ok=True)
        raise
    return {"chats": len(chat_ids), "messages": count, "workbooks": len(created_files), "chat_ids": chat_ids,
            "unavailable_previews": unavailable, "warnings": manifest.get("warnings", [])}

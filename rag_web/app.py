"""HTTP application for the local-only Query V3 web workspace."""
import argparse
import asyncio
import logging
from io import BytesIO
from uuid import uuid4
from zipfile import BadZipFile, ZipFile
from pathlib import Path
from urllib.parse import urlsplit

from aiohttp import web

from rag_v3.query_plan import catalog
from rag_v3.store import ROOT, DATABASE
from rag_v3 import document_manager as documents
from .presentation import stale_sources
from .backup import BackupError, MAX_ARCHIVE_BYTES, make_backup, restore_backup
from .presentation import markdown_html, source_image
from .storage import ChatStore
from .worker import DEFAULT_SETTINGS, run_job

STATIC = Path(__file__).with_name("static")
LOG = logging.getLogger(__name__)
LOOPBACK = {"localhost","127.0.0.1","::1"}
DB = web.AppKey("db",Path)
DATA_DIR = web.AppKey("data_dir",Path)
DEFAULTS = web.AppKey("defaults",dict)
STORE = web.AppKey("store",ChatStore)
INDEX_LOCK = web.AppKey("index_lock",asyncio.Lock)
SOURCE_ROOT = web.AppKey("source_root",Path)


def public_message(message, db=None):
    payload = message["payload"]
    return {**{key:message[key] for key in ("id","seq","role","content","status","progress","created","standalone")},
            "html":markdown_html(message["content"],payload.get("sources",[])) if message["role"]=="assistant" else "",
            "audit_html":markdown_html(payload.get("audit",""),payload.get("sources",[])),
            "charts":payload.get("charts",[]),"sources":[{key:source[key] for key in ("company","file","location","preview")} for source in payload.get("sources",[])],
            "visual_request":payload.get("visual_request",False),"download":payload.get("download",False),
            "stale_sources":stale_sources(message,db) if db is not None else []}


@web.middleware
async def local_security(request, handler):
    """Loopback only; reject browser cross-site requests and DNS rebinding."""
    try:
        host = urlsplit("//"+request.host).hostname
        origin = request.headers.get("Origin")
        origin_host = urlsplit(origin).netloc if origin else None
    except ValueError:
        raise web.HTTPForbidden()
    if (host not in LOOPBACK or (origin and origin_host != request.host)
            or request.headers.get("Sec-Fetch-Site") == "cross-site"):
        raise web.HTTPForbidden(text="This is a private local application.")
    if request.method not in {"GET","HEAD"} and request.headers.get("X-Query-Client")!="local":
        raise web.HTTPForbidden(text="Missing local application header.")
    try:
        response = await handler(request)
    except web.HTTPException as error:
        if request.path.startswith("/api/"):
            response = web.json_response({"error":error.text},status=error.status)
        else:
            raise
    response.headers.update({
        "Cache-Control":"no-store",
        "X-Content-Type-Options":"nosniff",
        "X-Frame-Options":"DENY",
        "Referrer-Policy":"no-referrer",
        "Content-Security-Policy":"default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'",
    })
    return response


async def worker_loop(app):
    while True:
        try:
            async with app[INDEX_LOCK]:
                job = await asyncio.to_thread(app[STORE].claim)
                if job:
                    await asyncio.to_thread(run_job,app[STORE],job,app[DB],app[DATA_DIR],app[DEFAULTS])
            if not job:
                await asyncio.sleep(.65)
        except Exception:
            LOG.exception("Background query queue encountered an error")
            await asyncio.sleep(2)


async def start_worker(app):
    app[STORE].recover_interrupted()
    task = asyncio.create_task(worker_loop(app))
    yield
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


def integer(value, default, low, high):
    try:
        return min(high,max(low,int(value)))
    except (ValueError,TypeError):
        return default


async def read_json(request):
    try:
        data = await request.json()
    except (ValueError,TypeError):
        raise web.HTTPBadRequest(text="Expected a JSON object.")
    if not isinstance(data,dict):
        raise web.HTTPBadRequest(text="Expected a JSON object.")
    return data


def get_chat(request):
    chat = request.app[STORE].get_chat(request.match_info["chat_id"])
    if not chat:
        raise web.HTTPNotFound(text="Conversation not found.")
    return chat


def get_message(request):
    message = request.app[STORE].message(request.match_info["message_id"])
    if not message:
        raise web.HTTPNotFound(text="Message not found.")
    return message


async def index(request):
    return web.FileResponse(STATIC/"index.html")


async def info(request):
    def index_info():
        try:
            entries = catalog(request.app[DB])
            return {"companies":list(entries),"files":sum(len(e["files"]) for e in entries.values()),
                    "available":True}
        except (FileNotFoundError,LookupError):
            return {"companies":[],"files":0,"available":False}
    result = await asyncio.to_thread(index_info)
    result["model"] = request.app[DEFAULTS]["model"]
    result["vision_model"] = request.app[DEFAULTS].get("vision_model")
    return web.json_response(result)


async def chats(request):
    offset = integer(request.query.get("offset"),0,0,2**31-1)
    search = request.query.get("q","")[:200]
    rows = request.app[STORE].list_chats(search,offset,51)
    return web.json_response({"chats":rows[:50],"more":len(rows)>50})


async def create_chat(request):
    return web.json_response(request.app[STORE].create(),status=201)


async def rename_chat(request):
    chat = get_chat(request)
    data = await read_json(request)
    title = data.get("title")
    if not isinstance(title,str) or not title.strip() or len(title)>100:
        raise web.HTTPBadRequest(text="Enter a title of 1–100 characters.")
    request.app[STORE].rename(chat["id"],title.strip())
    return web.json_response(request.app[STORE].get_chat(chat["id"]))


async def delete_chat(request):
    chat = get_chat(request)
    ids = request.app[STORE].delete(chat["id"]) or []
    for message_id in ids:
        try:
            (request.app[DATA_DIR]/"exports"/(message_id+".xlsx")).unlink(missing_ok=True)
        except OSError:
            LOG.warning("Could not remove an export for deleted conversation %s",chat["id"])
    return web.json_response({"deleted":True})


async def messages(request):
    chat = get_chat(request)
    before = integer(request.query.get("before"),2**63-1,1,2**63-1)
    rows = request.app[STORE].messages(chat["id"],before,61)
    return web.json_response({"chat":chat,"messages":[public_message(row,request.app[DB]) for row in rows[-60:]],
                              "more":len(rows)>60})


async def add_message(request):
    chat = get_chat(request)
    upload = None
    if request.content_type == "multipart/form-data":
        data = {}
        workbook = None
        reader = await request.multipart()
        async for field in reader:
            if field.name == "question":
                raw = bytearray()
                while not field.at_eof():
                    raw.extend(await field.read_chunk(size=16384))
                    if len(raw)>12000*4:
                        raise web.HTTPBadRequest(text="The question is too long.")
                data["question"] = raw.decode("utf-8",errors="replace")
            elif field.name == "workbook" and workbook is None and str(field.filename or "").lower().endswith(".xlsx"):
                raw = bytearray()
                while not field.at_eof():
                    raw.extend(await field.read_chunk(size=65536))
                    if len(raw)>20*1024*1024:
                        raise web.HTTPBadRequest(text="Choose an Excel workbook smaller than 20 MB.")
                try:
                    with ZipFile(BytesIO(raw)) as archive:
                        if "xl/workbook.xml" not in archive.namelist() or sum(f.file_size for f in archive.infolist())>150*1024*1024:
                            raise ValueError("Not a supported workbook.")
                except (BadZipFile,ValueError):
                    raise web.HTTPBadRequest(text="Choose a valid .xlsx workbook.")
                workbook = raw
            else:
                raise web.HTTPBadRequest(text="Attach one .xlsx workbook only.")
        if workbook is None:
            raise web.HTTPBadRequest(text="Choose an Excel workbook.")
    else:
        data = await read_json(request)
        workbook = None
    question = data.get("question")
    if not isinstance(question,str) or not question.strip() or len(question)>12000:
        raise web.HTTPBadRequest(text="Enter a question of 1–12,000 characters.")
    try:
        # The query planner decides the research strategy from the question.
        # Ignore obsolete mode fields sent by older browser sessions.
        settings = {}
        if workbook is not None:
            token=uuid4().hex
            upload=request.app[DATA_DIR]/"uploads"/(token+".xlsx")
            upload.parent.mkdir(parents=True,exist_ok=True)
            with upload.open("xb") as stream:
                stream.write(workbook)
            settings["workbook_upload"] = token
        message_id = request.app[STORE].enqueue(chat["id"],question.strip(),settings)
    except (ValueError,LookupError) as error:
        if upload:
            upload.unlink(missing_ok=True)
        raise web.HTTPConflict(text=str(error))
    return web.json_response({"id":message_id},status=202)


async def message(request):
    return web.json_response(public_message(get_message(request),request.app[DB]))


async def preview(request):
    entry = get_message(request)
    sources = entry["payload"].get("sources",[])
    number = integer(request.match_info["number"],-1,-1,2**31-1)
    if not 0<=number<len(sources) or not sources[number]["preview"]:
        raise web.HTTPNotFound(text="Preview unavailable.")
    try:
        image = await asyncio.to_thread(source_image,request.app[DB],sources[number])
    except (ValueError,LookupError,FileNotFoundError) as error:
        raise web.HTTPNotFound(text=str(error))
    except Exception:
        LOG.exception("Source preview failed")
        raise web.HTTPServiceUnavailable(text="The report preview could not be rendered.")
    return web.Response(body=image,content_type="image/png")


async def download(request):
    entry = get_message(request)
    path = request.app[DATA_DIR]/"exports"/(entry["id"]+".xlsx")
    if not entry["payload"].get("download") or not path.is_file():
        raise web.HTTPNotFound(text="Workbook unavailable.")
    return web.FileResponse(path,headers={"Content-Disposition":'attachment; filename="Financials.xlsx"'})


async def export_chats(request):
    chat_id = request.match_info.get("chat_id")
    try:
        content = await asyncio.to_thread(make_backup,request.app[STORE],request.app[DATA_DIR],chat_id)
    except LookupError as error:
        raise web.HTTPNotFound(text=str(error))
    except BackupError as error:
        raise web.HTTPRequestEntityTooLarge(max_size=MAX_ARCHIVE_BYTES,actual_size=MAX_ARCHIVE_BYTES+1,text=str(error))
    from datetime import datetime, timezone
    date = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    name = f"Company-Financial-Analysis-{'chat' if chat_id else 'chats'}-{date}.zip"
    return web.Response(body=content,content_type="application/zip",
                        headers={"Content-Disposition":f'attachment; filename="{name}"'})


async def import_chats(request):
    # Only this endpoint accepts a large binary upload. Question and rename
    # requests retain their existing small request-body limits.
    if request.content_type != "application/zip":
        raise web.HTTPUnsupportedMediaType(text="Upload a Company Financial Analysis ZIP backup.")
    if request.content_length is not None and request.content_length > MAX_ARCHIVE_BYTES:
        raise web.HTTPRequestEntityTooLarge(max_size=MAX_ARCHIVE_BYTES,actual_size=request.content_length,
                                             text="Backup exceeds the 128 MiB archive limit.")
    body = await request.clone(client_max_size=MAX_ARCHIVE_BYTES+1).read()
    try:
        result = await asyncio.to_thread(restore_backup,request.app[STORE],request.app[DATA_DIR],request.app[DB],body)
    except BackupError as error:
        raise web.HTTPBadRequest(text=str(error))
    return web.json_response(result,status=201)


async def document_list(request):
    rows = await asyncio.to_thread(documents.list_documents,db=request.app[DB])
    return web.json_response({'documents':rows})


def document_ingestion_options(defaults):
    """Use the normal selective ingestion policy, not chat retrieval settings."""
    options = {'semantic':True,'vision':'auto',
               'embed_model':defaults.get('embed_model'),
               'vector_backend':defaults.get('vector_backend','chroma')}
    if defaults.get('vision_model'):
        options['vision_models']=[defaults['vision_model']]
    return options


async def document_action(request):
    """Only fixed operations over known document IDs, not arbitrary files or shell commands."""
    data = await read_json(request)
    action = request.match_info['action']
    db = request.app[DB]
    lock = request.app[INDEX_LOCK]
    if lock.locked():
        raise web.HTTPConflict(text='Research or document maintenance is running. Try again when it finishes.')
    async with lock:
        try:
            if action=='scan':
                model=request.app[DEFAULTS]['model'] if data.get('model_fallback') is True else None
                result=await asyncio.to_thread(documents.validate_documents,db=db,root=request.app[SOURCE_ROOT],model=model,refresh=data.get('refresh') is True)
                return web.json_response({'documents':result})
            if action=='audit':
                applied=data.get('apply') is True
                result=await asyncio.to_thread(documents.audit_documents,db=db,apply=applied)
                return web.json_response({'audit':result,'applied':applied})
            if action=='cleanup':
                return web.json_response(await asyncio.to_thread(documents.cleanup_document_vectors,db=db))
            if action in {'reingest','delete','exclude','restore'}:
                # The file reference comes from the server's listing. The path
                # and digest are comparisons only, never filesystem arguments.
                selection={key:data[key] for key in ('legacy_file_id','expected_path','expected_digest') if key in data}
                operations={'reingest':documents.reingest_document,'delete':documents.delete_document,
                            'exclude':documents.exclude_document,'restore':documents.restore_document}
                operation=operations[action]
                options=document_ingestion_options(request.app[DEFAULTS]) if action=='reingest' else {}
                task=asyncio.create_task(asyncio.to_thread(operation,data.get('id'),db=db,**selection,**options))
                try:
                    result=await asyncio.shield(task)
                except asyncio.CancelledError:
                    # Do not release the shared index lock while a disconnected
                    # browser's thread is still processing a file.
                    await asyncio.gather(task,return_exceptions=True)
                    raise
                return web.json_response({'result':result})
            doc_id=data.get('id')
            if type(doc_id) is not int or doc_id<1:
                raise ValueError('Select a validated document first.')
            operations={'approve':documents.approve_document,
                        'history':documents.document_history}
            if action not in operations:
                raise ValueError('Unknown document operation.')
            options={}
            if action=='approve':
                for key in ('company','reporting_period','document_type'):
                    if key in data:
                        if not isinstance(data[key],str) or len(data[key])>100:
                            raise ValueError('Invalid document metadata.')
                        options[key]=data[key]
                if 'fiscal_end' in data:
                    options['fiscal_end']=data['fiscal_end']
                for key in ('expected_path','expected_digest'):
                    if key in data:
                        options[key]=data[key]
            result=await asyncio.to_thread(operations[action],doc_id,db=db,**options)
            return web.json_response({'result':result})
        except (ValueError,TypeError,LookupError,OSError) as error:
            raise web.HTTPBadRequest(text=str(error))
        except Exception as error:
            if action!='reingest':
                raise
            LOG.exception('Selected document ingestion failed')
            raise web.HTTPServiceUnavailable(text=f'Re-ingestion could not complete: {error}')


def make_app(*, db=DATABASE, data_dir=ROOT/"web_data", defaults=None, worker=True, source_root=ROOT):
    app = web.Application(middlewares=[local_security],client_max_size=64*1024)
    app[DB],app[DATA_DIR] = Path(db),Path(data_dir)
    app[DEFAULTS] = {**DEFAULT_SETTINGS,**(defaults or {})}
    app[DEFAULTS].pop("llm",None)
    app[INDEX_LOCK],app[SOURCE_ROOT] = asyncio.Lock(),Path(source_root)
    app[STORE] = ChatStore(app[DATA_DIR]/"conversations.sqlite")
    app.add_routes([
        web.get("/",index),web.get("/api/info",info),web.get("/api/chats",chats),
        web.get("/api/documents",document_list),web.post("/api/documents/{action}",document_action),
        web.post("/api/chats",create_chat),web.get("/api/chats/{chat_id}/messages",messages),
        web.get("/api/backups/export",export_chats),web.post("/api/backups/import",import_chats),
        web.get("/api/chats/{chat_id}/export",export_chats),
        web.post("/api/chats/{chat_id}/messages",add_message),
        web.patch("/api/chats/{chat_id}",rename_chat),web.delete("/api/chats/{chat_id}",delete_chat),
        web.get("/api/messages/{message_id}",message),
        web.get("/api/messages/{message_id}/source/{number}",preview),
        web.get("/api/messages/{message_id}/download",download),
        web.static("/static",STATIC,show_index=False,follow_symlinks=False),
    ])
    if worker:
        app.cleanup_ctx.append(start_worker)
    return app


def main():
    parser = argparse.ArgumentParser(description="Local Query V3 financial research GUI")
    parser.add_argument("--port",type=int,default=8765)
    parser.add_argument("--model",default=DEFAULT_SETTINGS["model"])
    parser.add_argument("--vision-model",help="Optional installed Ollama vision model for image-based research.")
    parser.add_argument("--embedding-model",default=DEFAULT_SETTINGS["embed_model"])
    parser.add_argument("--vector-backend",choices=["chroma","sqlite"],default="chroma")
    parser.add_argument("--context",type=int,default=DEFAULT_SETTINGS["context"])
    parser.add_argument("--top-files",type=int,default=DEFAULT_SETTINGS["top_files"])
    parser.add_argument("--top-k",type=int,default=DEFAULT_SETTINGS["top_k"])
    parser.add_argument("--fallback-full-files",type=int,default=DEFAULT_SETTINGS["fallback_full_files"],
                        help="Number of top-ranked full documents per unresolved metric to scan (default: 1).")
    parser.add_argument("--fallback-full-scan",action="store_true",help="Let the local model read all text in those documents if targeted recovery fails; slower.")
    parser.add_argument("--fallback-vision-pages",type=int,default=3,
                        help="Maximum original-page vision calls per unresolved question (default: 3; 0 disables).")
    parser.add_argument("--db",type=Path,default=DATABASE,help="Path to an existing financial index.")
    parser.add_argument("--data-dir",type=Path,default=ROOT/"web_data",help="Private chat and download directory.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    defaults = {"model":args.model,"vision_model":args.vision_model,"embed_model":args.embedding_model,"vector_backend":args.vector_backend,
                "context":args.context,"top_files":args.top_files,"top_k":args.top_k,
                "fallback_full_files":args.fallback_full_files,"fallback_full_scan":args.fallback_full_scan,
                "fallback_vision_pages":args.fallback_vision_pages}
    web.run_app(make_app(db=args.db,data_dir=args.data_dir,defaults=defaults),host="127.0.0.1",port=args.port)


if __name__ == "__main__":
    main()

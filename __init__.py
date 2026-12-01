"""Serve the chat and share ComfyUI's prompt queue with LM Studio."""

import asyncio
import gc
import logging
import os
from functools import wraps
from pathlib import Path
from threading import Event
from time import time
from uuid import uuid4

import aiohttp
from aiohttp import web
from yarl import URL

import comfy.model_management as mm
import execution
from comfy.cli_args import args
from comfy_api.latest import ComfyExtension, io
from server import PromptServer


LM_STUDIO_PORT = 1234
LM_URL = URL(os.environ.get("GPU_QUEUE_LLM_URL", f"http://127.0.0.1:{LM_STUDIO_PORT}")).origin()
LM_TOKEN = os.environ.get("LM_API_TOKEN")
log = logging.getLogger(__name__)
PAGE = Path(__file__).with_name("lm-chat.html")
NODE_ID = "LMChatQueue"
routes = PromptServer.instance.routes
tickets = {}


class ChatTicket:
    def __init__(self):
        self.loop = asyncio.get_running_loop()
        self.ready = asyncio.Event()
        self.interrupted = asyncio.Event()
        self.finished = Event()
        self.error = None
        self.response = None


class LMChatQueue(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=NODE_ID,
            display_name="LM Studio Chat",
            category="utils",
            inputs=[io.String.Input("ticket_id")],
            outputs=[],
            is_output_node=True,
            is_dev_only=True,
        )

    @classmethod
    def execute(cls, ticket_id):
        ticket = tickets.get(ticket_id)
        if ticket is None or ticket.finished.is_set():
            return io.NodeOutput()
        ticket.loop.call_soon_threadsafe(ticket.ready.set)
        if ticket.error:
            raise RuntimeError(ticket.error)

        try:
            while not ticket.finished.wait(0.1):
                mm.throw_exception_if_processing_interrupted()
        except mm.InterruptProcessingException:
            ticket.loop.call_soon_threadsafe(ticket.interrupted.set)
            ticket.finished.wait()
            raise
        return io.NodeOutput()


def _session(timeout):
    headers = {"Authorization": f"Bearer {LM_TOKEN}"} if LM_TOKEN else {}
    return aiohttp.ClientSession(
        base_url=LM_URL,
        headers=headers,
        timeout=aiohttp.ClientTimeout(total=timeout, sock_connect=5),
        cookie_jar=aiohttp.DummyCookieJar(),
    )


async def _model_list(session):
    timeout = aiohttp.ClientTimeout(total=3)
    async with session.get("/api/v1/models", timeout=timeout, allow_redirects=False) as response:
        response.raise_for_status()
        return (await response.json())["models"]


async def _model_action(session, action, body):
    async with session.post(f"/api/v1/models/{action}", json=body, allow_redirects=False) as response:
        response.raise_for_status()
        return await response.json()


async def _unload_lm_studio():
    try:
        async with _session(60) as session:
            models = await _model_list(session)
            for model in models:
                for instance in model["loaded_instances"]:
                    await _model_action(session, "unload", {"instance_id": instance["id"]})
    except (aiohttp.ClientConnectionError, asyncio.TimeoutError):
        return
    except (aiohttp.ClientError, ValueError, KeyError, TypeError) as exc:
        log.warning("Could not unload LM Studio models at %s: %s", LM_URL, exc)


async def _prepare_model(session, model_id, context_length):
    models = await _model_list(session)
    model = next((m for m in models if m["key"] == model_id), None)
    if model is None:
        model = next((m for m in models if any(i["id"] == model_id for i in m["loaded_instances"])), None)
    if model is None:
        model = next((m for m in models if m["key"].rsplit("/", 1)[-1] == model_id), None)
    if model is None:
        return model_id

    for other in models:
        if other is not model:
            for instance in other["loaded_instances"]:
                await _model_action(session, "unload", {"instance_id": instance["id"]})

    instances = model["loaded_instances"]
    if context_length is None or (instances and all(
        i["config"]["context_length"] == context_length for i in instances
    )):
        return model_id

    for instance in instances:
        await _model_action(session, "unload", {"instance_id": instance["id"]})
    loaded = await _model_action(session, "load", {"model": model["key"], "context_length": context_length})
    return loaded["instance_id"]


# The worker handles its free_memory flag after executing a job. The chat needs
# the same cleanup on the worker before its node lets LM Studio start.
_execute_async = execution.PromptExecutor.execute_async


@wraps(_execute_async)
async def _execute_with_lm_studio(executor, prompt, prompt_id, *args, **kwargs):
    ticket = tickets.get(prompt_id)
    if ticket is None:
        await _unload_lm_studio()
    elif not ticket.finished.is_set():
        try:
            executor.reset()
            mm.unload_all_models()
            gc.collect()
            mm.soft_empty_cache()
        except Exception as exc:
            log.exception("Could not free ComfyUI memory for LM Studio")
            ticket.error = f"Could not free ComfyUI memory: {exc}"
    return await _execute_async(executor, prompt, prompt_id, *args, **kwargs)


class LMChatExtension(ComfyExtension):
    async def get_node_list(self):
        return [LMChatQueue]


async def comfy_entrypoint():
    execution.PromptExecutor.execute_async = _execute_with_lm_studio
    return LMChatExtension()


@routes.get("/chat")
async def chat_page(request):
    return web.FileResponse(PAGE, headers={"Cache-Control": "no-cache"})


def _error(status, message):
    return web.json_response({"error": {"message": message}}, status=status)


@routes.get("/lm/v1/models")
@routes.get("/lm/api/v0/models")
@routes.get("/lm/api/v1/models")
async def list_models(request):
    try:
        async with _session(10) as session:
            async with session.get(request.path.removeprefix("/lm"), allow_redirects=False) as upstream:
                return web.Response(status=upstream.status, body=await upstream.read(),
                                    content_type=upstream.content_type)
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
        return _error(502, f"LM Studio is not responding at {LM_URL}")


async def _watch_chat(request, queue, prompt_id, ticket):
    while not ticket.interrupted.is_set():
        transport = request.transport
        if transport is None or transport.is_closing():
            return 499, "The chat client disconnected"
        if not ticket.ready.is_set():
            running, pending = queue.get_current_queue_volatile()
            if not any(item[1] == prompt_id for item in running + pending):
                # ready and the queue snapshot are updated on different threads.
                await asyncio.sleep(0)
                if not ticket.ready.is_set():
                    return 503, "The request was removed from the ComfyUI queue"
        try:
            await asyncio.wait_for(ticket.interrupted.wait(), 0.2)
        except asyncio.TimeoutError:
            continue
    return 503, "Text generation was interrupted in ComfyUI"


async def _stream_error(ticket, status, message):
    response = ticket.response
    if response is None or not response.prepared:
        return _error(status, message)
    if status != 499 and response.content_type == "text/event-stream":
        try:
            data = _error(status, message).body
            await response.write(b"\n\ndata: " + data + b"\n\n")
            await response.write_eof()
        except ConnectionResetError:
            pass
    else:
        response.force_close()
    return response


async def _run_chat(request, ticket, payload):
    await ticket.ready.wait()
    if ticket.error:
        return _error(500, ticket.error)

    context_length = payload.pop("lm_chat_context_length", None)
    try:
        async with _session(3600) as session:
            if isinstance(payload.get("model"), str):
                payload["model"] = await _prepare_model(session, payload["model"], context_length)
            async with session.post("/v1/chat/completions", json=payload, allow_redirects=False) as upstream:
                response = web.StreamResponse(status=upstream.status, headers={
                    "Content-Type": upstream.headers.get("Content-Type", "application/json"),
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                })
                # Streaming sends headers before the CORS middleware can add them.
                if args.enable_cors_header:
                    response.headers["Access-Control-Allow-Origin"] = args.enable_cors_header
                ticket.response = response
                await response.prepare(request)
                async for chunk in upstream.content.iter_any():
                    await response.write(chunk)
                await response.write_eof()
                return response
    except ConnectionResetError:
        return await _stream_error(ticket, 499, "The chat client disconnected")
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, KeyError) as exc:
        log.warning("LM Studio chat request failed: %s", exc)
        return await _stream_error(ticket, 502, f"LM Studio request failed: {exc}")


@routes.post("/lm/v1/chat/completions")
async def chat_completion(request):
    try:
        payload = await request.json()
    except ValueError:
        return _error(400, "Expected a JSON request")
    if not isinstance(payload, dict):
        return _error(400, "Expected a JSON object")
    context_length = payload.get("lm_chat_context_length")
    if context_length is not None and type(context_length) is not int:
        return _error(400, "Expected an integer context length")

    server = PromptServer.instance
    queue = server.prompt_queue
    prompt_id = str(uuid4())
    ticket = tickets[prompt_id] = ChatTicket()
    prompt = {"1": {"class_type": NODE_ID, "inputs": {"ticket_id": prompt_id},
                    "_meta": {"title": "LM Studio Chat"}}}
    number = server.number
    server.number += 1
    queue.put((number, prompt_id, prompt, {"create_time": int(time() * 1000)}, ["1"], {}))

    job = asyncio.create_task(_run_chat(request, ticket, payload))
    watch = asyncio.create_task(_watch_chat(request, queue, prompt_id, ticket))
    try:
        done, _ = await asyncio.wait((job, watch), return_when=asyncio.FIRST_COMPLETED)
        if job in done:
            return job.result()
        job.cancel()
        await asyncio.gather(job, return_exceptions=True)
        return await _stream_error(ticket, *watch.result())
    finally:
        job.cancel()
        watch.cancel()
        try:
            await asyncio.gather(job, watch, return_exceptions=True)
        finally:
            ticket.finished.set()
            queue.delete_queue_item(lambda item: item[1] == prompt_id)
            tickets.pop(prompt_id, None)


"""The HTTP API, built with FastAPI.

Run it:
    uvicorn specdec.server:app --port 8000        (with python/ on PYTHONPATH)
then open http://localhost:8000/docs for interactive documentation.

Settings come from environment variables (see ServiceConfig.from_env):
    MODEL_DIR=models  TARGET_MODEL=gpt2-xl  DRAFT_MODEL=gpt2  DEVICE=auto
    MAX_TOKENS_LIMIT=512  CORS_ORIGINS=*

Endpoints:
    GET  /health     which models are loaded, and where
    POST /generate   generate text; streams Server-Sent Events by default
    GET  /           the playground web page (frontend/), if it has been built

Serving the page from the same server means one address gives both the page
and the API, e.g. a single Colab link for a live GPU demo.

Why Server-Sent Events (SSE): the browser receives each round the moment it
happens over one ordinary HTTP response, which is all a one-way stream
needs (WebSockets would add a two-way protocol for no benefit).
"""
from __future__ import annotations

import json
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from .service import GenerationService, RequestError, ServiceConfig


class GenerateRequest(BaseModel):
    # The example the /docs page pre-fills under "Try it out". Without it, the
    # page fills in EVERY field, including both `prompt` and `prompt_ids`,
    # which the server (correctly) rejects, since only one is allowed.
    model_config = ConfigDict(json_schema_extra={"examples": [{
        "prompt": "The best thing about Texas A&M is", "max_tokens": 40,
        "temperature": 0.0, "k": 5, "mode": "speculative",
        "repetition_penalty": 1.2, "no_repeat_ngram": 3, "stream": False}]})

    prompt: Optional[str] = Field(None, description="Text to continue.")
    prompt_ids: Optional[list[int]] = Field(None, description="Or: token ids to continue.")
    max_tokens: int = Field(64, ge=1, le=4096, description="Tokens to generate.")
    temperature: float = Field(0.0, ge=0.0, le=2.0,
                               description="0 = always the most likely token (greedy).")
    k: int = Field(4, ge=1, le=7, description="Draft guesses per round (speculative mode).")
    mode: Literal["speculative", "target", "draft"] = Field(
        "speculative", description="speculative = draft guesses, target checks; "
                                   "target / draft = that model alone.")
    seed: int = Field(42, ge=0, description="Random seed (used when temperature > 0).")
    repetition_penalty: float = Field(
        1.0, ge=1.0, le=2.0,
        description="Makes tokens already in the text less likely (CTRL-style). 1 = off; 1.2 is typical.")
    no_repeat_ngram: int = Field(
        0, ge=0, le=10, description="Never repeat a phrase of this many tokens. 0 = off; 3 is typical.")
    stream: bool = Field(True, description="Stream Server-Sent Events, or return one JSON.")


def _sse(event: dict) -> str:
    return f"event: {event['event']}\ndata: {json.dumps(event['data'])}\n\n"


def create_app(service: Optional[GenerationService] = None,
               config: Optional[ServiceConfig] = None) -> FastAPI:
    """Builds the app. Tests pass a ready `service`; otherwise models are loaded
    from `config` (default: environment variables) when the server starts."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        owned = service is None
        app.state.service = service or await run_in_threadpool(
            GenerationService.from_config, config or ServiceConfig.from_env())
        yield
        if owned:
            app.state.service.close()

    app = FastAPI(title="specdec-engine",
                  description="GPT-2 inference engine in C++/CUDA with speculative decoding.",
                  version="0.5.0", lifespan=lifespan)
    # Lets a web page on another address (the Phase 6 frontend) call this API.
    app.add_middleware(CORSMiddleware,
                       allow_origins=os.environ.get("CORS_ORIGINS", "*").split(","),
                       allow_methods=["GET", "POST"], allow_headers=["*"])

    @app.get("/health")
    def health(request: Request) -> dict:
        return request.app.state.service.health()

    @app.post("/generate")
    async def generate(req: GenerateRequest, request: Request):
        svc: GenerationService = request.app.state.service
        try:
            params = svc.params(prompt=req.prompt, prompt_ids=req.prompt_ids,
                                max_tokens=req.max_tokens, temperature=req.temperature,
                                k=req.k, mode=req.mode, seed=req.seed,
                                repetition_penalty=req.repetition_penalty,
                                no_repeat_ngram=req.no_repeat_ngram)
        except RequestError as e:
            raise HTTPException(status_code=400, detail=str(e))

        if not req.stream:
            return await run_in_threadpool(svc.run, params)

        cancel = threading.Event()

        async def events():
            try:
                async for ev in iterate_in_threadpool(svc.stream(params, cancel)):
                    yield _sse(ev)
            finally:
                cancel.set()  # client disconnected or stream ended: stop the engine

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache",
                                          "X-Accel-Buffering": "no"})

    # The built web page (npm run build in frontend/), served at "/". Mounted
    # last, so /health, /generate and /docs keep priority.
    frontend = Path(os.environ.get("FRONTEND_DIR",
                                   Path(__file__).resolve().parents[2] / "frontend" / "dist"))
    if (frontend / "index.html").exists():
        app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")

    return app


app = create_app()

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, StrictBool

from .features import Transaction
from .model import Scorer, artifact_dir
from .monitor import Monitor


def create_app(serverless=False):
    @asynccontextmanager
    async def lifespan(app):
        if not hasattr(app.state, "scorer"):
            app.state.scorer = Scorer(artifact_dir())
            app.state.monitor = Monitor(app.state.scorer.metadata["reference"]) if not serverless else None
        yield

    app = FastAPI(title="SentinelGuard", version="1.0.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ready", "model_version": app.state.scorer.metadata["model_version"]}

    @app.post("/score")
    def score(transaction: Transaction, explain: bool = True):
        started = perf_counter()
        result, values = app.state.scorer.score(transaction, explain)
        elapsed = perf_counter() - started
        result.update(
            scoring_id=uuid4().hex, scored_at=datetime.now(timezone.utc).isoformat(),
            inference_ms=elapsed * 1000,
        )
        if app.state.monitor:
            app.state.monitor.record(result["scoring_id"], values, result, elapsed, explain)
        return result

    if not serverless:
        @app.get("/monitor")
        def monitor():
            return app.state.monitor.snapshot()

        @app.get("/evaluation")
        def evaluation():
            return {key: value for key, value in app.state.scorer.metadata.items() if key != "reference"}

        @app.get("/metrics", include_in_schema=False)
        def metrics():
            app.state.monitor.snapshot()
            return Response(generate_latest(app.state.monitor.registry), headers={"Content-Type": CONTENT_TYPE_LATEST})

        @app.put("/outcomes/{scoring_id}")
        def record_outcome(scoring_id: str, outcome: Outcome):
            if not app.state.monitor.label(scoring_id, outcome.is_fraud):
                raise HTTPException(status_code=404, detail="Scoring ID is outside the active monitoring window.")
            return {"scoring_id": scoring_id, "is_fraud": outcome.is_fraud}

    return app


class Outcome(BaseModel):
    is_fraud: StrictBool


app = create_app()

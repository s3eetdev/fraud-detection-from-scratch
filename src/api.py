import logging
import os
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from time import perf_counter

from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StrictInt, StrictStr

from src.data import raw_records_to_frame
from src.predict import BundlePredictor, load_feature_state, transform_raw_features


LOGGER = logging.getLogger("uvicorn.error")
DEFAULT_BUNDLE = Path(__file__).resolve().parents[1] / "models" / "complete"
MAX_BATCH_SIZE = 256


class Transaction(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)
    __pydantic_extra__: dict[str, StrictInt | FiniteFloat | StrictStr | None] = Field(init=False)

    TransactionID: int = Field(ge=0, le=2**63 - 1)
    TransactionDT: FiniteFloat = Field(ge=0, le=2**31 - 1)
    TransactionAmt: FiniteFloat = Field(ge=0)


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transactions: list[Transaction] = Field(min_length=1, max_length=MAX_BATCH_SIZE)


class Prediction(BaseModel):
    transaction_id: int
    fraud_probability: float = Field(ge=0, le=1)
    model: str


def create_app(models_dir: Path | None = None, model_name: str | None = None) -> FastAPI:
    config_dir = models_dir if models_dir is not None else Path(
        os.environ.get("FRAUD_MODELS_DIR", str(DEFAULT_BUNDLE))
    )
    config_model = model_name or os.environ.get("FRAUD_MODEL", "auto")
    prediction_lock = Lock()
    metrics_lock = Lock()
    statuses: Counter[int] = Counter()
    duration_sum = 0.0
    scored_count = 0

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state = load_feature_state(config_dir)
        predictor = BundlePredictor(config_dir, config_model)
        for columns, _, path in predictor.models.values():
            if list(columns) != state["processed_columns"]:
                raise ValueError(f"{path.name} does not match the saved feature schema")
        app.state.feature_state = state
        app.state.predictor = predictor
        LOGGER.info("Fraud model ready model=%s", predictor.selected)
        yield

    app = FastAPI(title="Fraud Detection", version="1.0", lifespan=lifespan)

    @app.middleware("http")
    async def monitor(request: Request, call_next):
        nonlocal duration_sum
        if request.url.path == "/metrics":
            return await call_next(request)
        start = perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            duration = perf_counter() - start
            with metrics_lock:
                statuses[status] += 1
                duration_sum += duration
            route = request.scope.get("route")
            LOGGER.info(
                "HTTP method=%s route=%s status=%d duration_ms=%.1f",
                request.method, getattr(route, "path", "unmatched"), status, duration * 1000,
            )

    @app.get("/health")
    def health():
        return {"status": "ok", "model": app.state.predictor.selected}

    @app.get("/metrics", response_class=Response)
    def metrics():
        with metrics_lock:
            lines = [
                "# TYPE fraud_http_requests_total counter",
                *(f'fraud_http_requests_total{{status="{status}"}} {count}'
                  for status, count in sorted(statuses.items())),
                "# TYPE fraud_http_request_duration_seconds summary",
                f"fraud_http_request_duration_seconds_count {statuses.total()}",
                f"fraud_http_request_duration_seconds_sum {duration_sum}",
                "# TYPE fraud_transactions_scored_total counter",
                f"fraud_transactions_scored_total {scored_count}",
            ]
        return Response("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")

    def score(transactions: list[Transaction]) -> list[Prediction]:
        nonlocal scored_count
        try:
            records = [transaction.model_dump() for transaction in transactions]
            raw = raw_records_to_frame(records)
        except (ValueError, OverflowError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        features = transform_raw_features(raw, app.state.feature_state)
        with prediction_lock:
            predicted = app.state.predictor.predict(features)
        results = [
            Prediction(transaction_id=int(identifier), fraud_probability=float(value),
                       model=app.state.predictor.selected)
            for identifier, value in predicted["isFraud"].items()
        ]
        with metrics_lock:
            scored_count += len(results)
        return results

    @app.post("/predict", response_model=Prediction)
    def predict(transaction: Transaction):
        return score([transaction])[0]

    @app.post("/predict/batch", response_model=list[Prediction])
    def predict_batch(batch: Batch):
        return score(batch.transactions)

    return app


app = create_app()

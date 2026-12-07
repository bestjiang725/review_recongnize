from contextlib import asynccontextmanager
import logging
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, StrictStr
from starlette.exceptions import HTTPException

from backend.model import ModelStatus, ReviewModel, load_model
from review_csv import MAX_FILE_BYTES, TEXT_ERRORS, InputError, check_upload, parse_reviews, prepare_text

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
logger = logging.getLogger("uvicorn.error")
MODEL_STATES = ("positive", "review", "suspected_negative", "invalid")


class PredictionRequest(BaseModel):
    text: StrictStr


class HealthResponse(BaseModel):
    status: Literal["ready"] = "ready"
    model_version: str


class PredictionResponse(BaseModel):
    model_status: ModelStatus
    negative_score: float
    model_version: str


class BatchItem(BaseModel):
    row_number: int
    text: str
    model_status: ModelStatus | Literal["invalid"]
    negative_score: float | None = None
    error_code: Literal["EMPTY_TEXT", "TEXT_TOO_LONG"] | None = None


class BatchResponse(BaseModel):
    model_version: str
    total_rows: int
    counts: dict[str, int]
    items: list[BatchItem]


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail


def error_response(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def get_model(request: Request) -> ReviewModel:
    model = request.app.state.model
    if model is None:
        raise InputError(503, "MODEL_UNAVAILABLE", "模型尚未就绪，请检查模型文件后重启接口服务。")
    return model


def predict_batch(model: ReviewModel, data: bytes, text_column: str) -> BatchResponse:
    records = parse_reviews(data, text_column)
    valid_texts = [record.cleaned for record in records if record.error_code is None]
    predictions = iter(model.predict(valid_texts) if valid_texts else ())
    counts = dict.fromkeys(MODEL_STATES, 0)
    items = []
    for record in records:
        status, score = ("invalid", None) if record.error_code else next(predictions)
        counts[status] += 1
        items.append(BatchItem(
            row_number=record.row_number,
            text=record.text,
            model_status=status,
            negative_score=score,
            error_code=record.error_code,
        ))
    return BatchResponse(
        model_version=model.metadata.model_version, total_rows=len(items), counts=counts, items=items
    )


def create_app(artifact_dir: Path = ARTIFACTS, model: ReviewModel | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(service: FastAPI):
        service.state.model = model
        if model is None:
            try:
                service.state.model = await run_in_threadpool(load_model, artifact_dir)
            except Exception as exc:
                logger.error("model_load_failed type=%s detail=%s", type(exc).__name__, exc)
        yield

    service = FastAPI(title="中文外卖差评筛查接口", version="1.0.0", lifespan=lifespan)

    @service.middleware("http")
    async def log_request(request: Request, call_next):
        start = perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:
            # Exception messages may contain request input. Log location and type only.
            traceback = exc.__traceback__
            while traceback.tb_next is not None:
                traceback = traceback.tb_next
            logger.error(
                "prediction_error type=%s location=%s:%d",
                type(exc).__name__, traceback.tb_frame.f_code.co_name, traceback.tb_lineno,
            )
            response = error_response(500, "INTERNAL_ERROR", "处理失败，请稍后重试。")
        if request.url.path.startswith("/api/v1/"):
            route = request.scope.get("route")
            logger.info(
                "request method=%s route=%s status=%d rows=%d elapsed_ms=%.1f",
                request.method, getattr(route, "path", "unknown"), response.status_code,
                getattr(request.state, "rows", 0), (perf_counter() - start) * 1000,
            )
        return response

    @service.exception_handler(InputError)
    async def handle_input_error(request: Request, exc: InputError):
        return error_response(exc.status, exc.code, exc.message)

    @service.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError):
        return error_response(422, "INVALID_REQUEST", "请求字段缺失或类型不正确，请检查评论文本或上传文件。")

    @service.exception_handler(HTTPException)
    async def handle_http_error(request: Request, exc: HTTPException):
        if exc.status_code == 400:
            return error_response(422, "INVALID_REQUEST", "无法读取上传表单，请重新选择 CSV 后重试。")
        return error_response(exc.status_code, "INVALID_REQUEST", "请求地址或方法无效。")

    @service.get("/api/v1/health", responses={503: {"model": ErrorResponse}})
    def health(request: Request) -> HealthResponse:
        return HealthResponse(model_version=get_model(request).metadata.model_version)

    @service.post("/api/v1/predictions", responses={
        status: {"model": ErrorResponse} for status in (422, 500, 503)
    })
    def predict(request: Request, body: PredictionRequest) -> PredictionResponse:
        active_model = get_model(request)
        cleaned, error_code = prepare_text(body.text)
        if error_code:
            raise InputError(422, "INVALID_REQUEST", TEXT_ERRORS[error_code])
        (status, score), = active_model.predict([cleaned])
        request.state.rows = 1
        return PredictionResponse(
            model_status=status, negative_score=score, model_version=active_model.metadata.model_version
        )

    @service.post("/api/v1/batch-predictions", responses={
        status: {"model": ErrorResponse} for status in (400, 413, 422, 500, 503)
    })
    async def batch_predict(
        request: Request, file: Annotated[UploadFile, File()], text_column: Annotated[str, Form()] = "review"
    ) -> BatchResponse:
        active_model = get_model(request)
        filename = file.filename or ""
        check_upload(filename, file.size or 0)
        data = await file.read(MAX_FILE_BYTES + 1)
        check_upload(filename, len(data))
        # FastAPI treats an empty optional form value as omitted. Preserve an explicitly empty column.
        if (await request.form()).get("text_column") == "":
            text_column = ""
        result = await run_in_threadpool(predict_batch, active_model, data, text_column)
        request.state.rows = result.total_rows
        return result

    return service


app = create_app()

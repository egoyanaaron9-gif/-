from contextlib import asynccontextmanager
import hmac
import logging
from typing import Any

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse

from app.config import Settings, get_settings
from app.model import load_model_bundle, predict_probabilities
from app.preprocessing import InvalidImageError, preprocess_image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rpsvision")
security = HTTPBasic(auto_error=False)


def error_response(status_code: int, code: str, message: str, headers: dict | None = None):
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message}},
        headers=headers,
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    app_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = None
        app.state.class_names = ["paper", "rock", "scissors"]
        try:
            model, class_names = load_model_bundle(app_settings)
            app.state.model = model
            app.state.class_names = class_names
            logger.info("Модель загружена: %s", app_settings.model_path)
        except Exception:
            # Keep the API alive so /health can report MODEL_NOT_READY.
            logger.exception("Не удалось загрузить модель")
        yield
        app.state.model = None

    api = FastAPI(
        title="RPSVision API",
        description="Классификация изображений: paper, rock, scissors.",
        version=app_settings.version,
        lifespan=lifespan,
    )
    api.state.settings = app_settings

    @api.exception_handler(StarletteHTTPException)
    async def handle_http_error(request: Request, exc: StarletteHTTPException):
        detail = exc.detail if isinstance(exc.detail, dict) else {}
        code = detail.get("code", "HTTP_ERROR")
        message = detail.get("message", str(exc.detail))
        return error_response(exc.status_code, code, message, exc.headers)

    @api.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError):
        return error_response(422, "INVALID_PARAMETERS", "Проверьте параметры запроса.")

    @api.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception):
        logger.exception("Внутренняя ошибка API", exc_info=exc)
        return error_response(500, "INTERNAL_ERROR", "Внутренняя ошибка сервера.")

    def require_auth(credentials: HTTPBasicCredentials | None = Depends(security)):
        valid_user = credentials is not None and hmac.compare_digest(
            credentials.username, app_settings.api_user
        )
        valid_password = credentials is not None and hmac.compare_digest(
            credentials.password, app_settings.api_password
        )
        if not (valid_user and valid_password):
            raise HTTPException(
                status_code=401,
                detail={"code": "UNAUTHORIZED", "message": "Требуется корректная Basic Auth авторизация."},
                headers={"WWW-Authenticate": "Basic"},
            )

    def check_model(request: Request):
        model = request.app.state.model
        if model is None:
            raise HTTPException(
                status_code=503,
                detail={"code": "MODEL_NOT_READY", "message": "Модель не загружена или недоступна."},
            )
        return model

    async def read_image_file(upload: UploadFile) -> tuple[str, bytes]:
        data = await upload.read(app_settings.max_file_size_bytes + 1)
        await upload.close()
        if not data:
            raise HTTPException(
                status_code=400,
                detail={"code": "INVALID_IMAGE", "message": "Файл пустой."},
            )
        if len(data) > app_settings.max_file_size_bytes:
            raise HTTPException(
                status_code=413,
                detail={"code": "FILE_TOO_LARGE", "message": "Превышен допустимый размер файла."},
            )
        return upload.filename or "image", data

    def make_prediction(model: Any, class_names: list[str], image_bytes: bytes, top_k: int):
        try:
            image = preprocess_image(image_bytes)
        except InvalidImageError as exc:
            raise HTTPException(
                status_code=400,
                detail={"code": "INVALID_IMAGE", "message": str(exc)},
            ) from exc

        try:
            probabilities = predict_probabilities(model, image)
            if len(probabilities) != len(class_names):
                raise ValueError("Размер выхода модели не совпадает с количеством классов.")
            order = probabilities.argsort()[::-1][:top_k]
            top = [
                {"class": class_names[int(index)], "confidence": float(probabilities[index])}
                for index in order
            ]
            best = top[0]
            return {
                "predicted_class": best["class"],
                "confidence": best["confidence"],
                "top_k": top,
            }
        except Exception as exc:
            logger.exception("Ошибка при выполнении предсказания")
            raise HTTPException(
                status_code=500,
                detail={"code": "INTERNAL_ERROR", "message": "Не удалось выполнить предсказание."},
            ) from exc

    @api.get("/health")
    async def health(request: Request):
        loaded = request.app.state.model is not None
        body = {"status": "ok" if loaded else "model_not_ready", "model_loaded": loaded}
        return JSONResponse(status_code=200 if loaded else 503, content=body)

    @api.get("/info")
    async def info(request: Request):
        return {
            "name": "RPSVision",
            "version": app_settings.version,
            "classes": request.app.state.class_names,
            "input_size": [128, 128, 3],
            "color_mode": "RGB",
            "preprocessing": "EXIF transpose, RGB, resize 128x128 bilinear; model applies Rescaling(1/255)",
            "model_loaded": request.app.state.model is not None,
        }

    @api.post("/predict")
    async def predict(
        request: Request,
        file: UploadFile = File(...),
        top_k: int = Query(default=3, ge=1, le=3),
        _auth: None = Depends(require_auth),
        model: Any = Depends(check_model),
    ):
        filename, image_bytes = await read_image_file(file)
        result = make_prediction(model, request.app.state.class_names, image_bytes, top_k)
        return {"filename": filename, **result}

    @api.post("/predict/batch")
    async def predict_batch(
        request: Request,
        files: list[UploadFile] = File(...),
        top_k: int = Query(default=3, ge=1, le=3),
        _auth: None = Depends(require_auth),
        model: Any = Depends(check_model),
    ):
        if not files:
            raise HTTPException(
                status_code=422,
                detail={"code": "INVALID_PARAMETERS", "message": "Загрузите хотя бы одно изображение."},
            )
        if len(files) > app_settings.max_batch_files:
            raise HTTPException(
                status_code=413,
                detail={"code": "BATCH_TOO_LARGE", "message": f"Максимум файлов в пакете: {app_settings.max_batch_files}."},
            )
        results = []
        for upload in files:
            filename, image_bytes = await read_image_file(upload)
            result = make_prediction(model, request.app.state.class_names, image_bytes, top_k)
            results.append({"filename": filename, **result})
        return {"count": len(results), "predictions": results}

    return api


app = create_app()

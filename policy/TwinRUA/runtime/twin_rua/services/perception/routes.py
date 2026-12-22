"""Typed perception endpoints mounted on the common ASGI host."""
import asyncio
import base64
import binascii

from fastapi import APIRouter
from starlette.concurrency import run_in_threadpool

from twin_rua.services.errors import ServiceError

from .backend import InvalidImage, InvalidQuery, SegmentInput
from .codec import decode_request, encode_result
from .contracts import FrameBatch, PerceptionInfo, SegmentRequest, SegmentResponse
from .service import PerceptionService


def _decode_frame_batch(request: FrameBatch) -> tuple[dict[str, list], list[tuple[str, SegmentInput]]]:
    output: dict[str, list] = {}
    items: list[tuple[str, SegmentInput]] = []
    for camera, group in request.cameras.items():
        try:
            rgb = base64.b64decode(group.image_base64, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise InvalidImage("image_base64 is invalid") from exc
        if not rgb:
            raise InvalidImage("image_base64 is empty")
        output[camera] = []
        for query in group.points:
            items.append((camera, SegmentInput(rgb, query, 0)))
    return output, items


def _encode_frame_results(
    output: dict[str, list],
    cameras: list[str],
    results: list,
) -> dict[str, list]:
    for camera, result in zip(cameras, results, strict=True):
        output[camera].append(encode_result(result))
    return output


def build_router(service: PerceptionService) -> APIRouter:
    router = APIRouter()

    @router.get("/healthz")
    async def health():
        return {"status": "ok"}

    @router.get("/info", response_model=PerceptionInfo)
    async def info():
        return service.info()

    @router.post("/segment", response_model=SegmentResponse)
    async def segment(request: SegmentRequest):
        try:
            item = await run_in_threadpool(decode_request, request)
            future = service.enqueue(item)
            # Shield the shared batch result from an HTTP disconnect cancellation.
            result = await asyncio.shield(asyncio.wrap_future(future))
            return await run_in_threadpool(encode_result, result)
        except ServiceError:
            raise
        except InvalidImage as exc:
            raise ServiceError("invalid_image", str(exc), status=422) from exc
        except InvalidQuery as exc:
            raise ServiceError("invalid_query", str(exc), status=422) from exc
        except Exception as exc:
            raise ServiceError("backend_failure", str(exc), status=500) from exc

    @router.post("/segment/frame")
    async def frame_points(request: FrameBatch):
        # Enqueue all camera/point prompts before awaiting so BatchWorker collects
        # the full multi-camera exposure into one GPU batch instead of serial size-1 waits.
        try:
            output, items = await run_in_threadpool(_decode_frame_batch, request)
            if not items:
                return output
            cameras = [camera for camera, _ in items]
            futures = [
                asyncio.shield(asyncio.wrap_future(service.enqueue(segment_input)))
                for _, segment_input in items
            ]
            results = await asyncio.gather(*futures)
            return await run_in_threadpool(_encode_frame_results, output, cameras, list(results))
        except ServiceError:
            raise
        except InvalidImage as exc:
            raise ServiceError("invalid_image", str(exc), status=422) from exc
        except InvalidQuery as exc:
            raise ServiceError("invalid_query", str(exc), status=422) from exc
        except Exception as exc:
            raise ServiceError("backend_failure", str(exc), status=500) from exc

    return router

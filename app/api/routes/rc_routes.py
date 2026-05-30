"""RC extraction endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, UploadFile

from app.api.dependencies.container import get_extract_use_case, get_image_loader
from app.api.dependencies.security import require_api_key
from app.application.use_cases.extract_rc_use_case import ExtractRCUseCase
from app.domain.models.image import ImageSide
from app.infrastructure.storage.image_loader import ImageLoader
from app.schemas.responses import ErrorResponse, RCExtractionResponse

router = APIRouter(prefix="/rc", tags=["RC Extraction"])


@router.post(
    "/extract",
    response_model=RCExtractionResponse,
    summary="Extract structured data from RC images",
    responses={
        400: {"model": ErrorResponse, "description": "Invalid image upload"},
        401: {"model": ErrorResponse, "description": "Missing/invalid API key"},
        422: {"model": ErrorResponse, "description": "Validation failure"},
        502: {"model": ErrorResponse, "description": "Upstream provider failure"},
    },
    dependencies=[Depends(require_api_key)],
)
async def extract_rc(
    front_image: UploadFile = File(..., description="Front side of the RC."),
    back_image: UploadFile = File(..., description="Back side of the RC."),
    image_loader: ImageLoader = Depends(get_image_loader),
    use_case: ExtractRCUseCase = Depends(get_extract_use_case),
) -> RCExtractionResponse:
    """Extract structured fields from the front and back RC images.

    The active extraction pipeline (OCR+LLM or VLM) is chosen by configuration;
    the request/response contract is identical regardless.
    """

    front = image_loader.build(
        content=await front_image.read(),
        content_type=front_image.content_type,
        filename=front_image.filename,
        side=ImageSide.FRONT,
    )
    back = image_loader.build(
        content=await back_image.read(),
        content_type=back_image.content_type,
        filename=back_image.filename,
        side=ImageSide.BACK,
    )

    return await use_case.execute([front, back])

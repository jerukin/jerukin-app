import cloudinary
import cloudinary.uploader

from api.config import get_settings

_configured = False


def _init():
    global _configured
    if not _configured:
        s = get_settings()
        cloudinary.config(
            cloud_name=s.cloudinary_cloud_name,
            api_key=s.cloudinary_api_key,
            api_secret=s.cloudinary_api_secret,
            secure=True,
        )
        _configured = True


def upload_image(data: bytes, session_id: str) -> dict:
    """Upload bytes gambar. Return {'url': ..., 'public_id': ...}."""
    _init()
    res = cloudinary.uploader.upload(
        data,
        folder=f"{get_settings().cloudinary_folder}/{session_id}",
        resource_type="image",
        # gambar dibatasi agar hemat storage
        transformation=[{"width": 1024, "height": 1024, "crop": "limit"}],
    )
    return {"url": res["secure_url"], "public_id": res["public_id"]}


def delete_image(public_id: str) -> None:
    _init()
    cloudinary.uploader.destroy(public_id)

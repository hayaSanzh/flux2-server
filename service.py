import os
import io
import base64
import threading

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from PIL import Image

import torch
from diffusers import Flux2Pipeline

app = FastAPI()

# ===== глобальные штуки =====
_pipe = None
_pipe_lock = threading.Lock()


class TryOnRequest(BaseModel):
    prompt: str | None = None
    negative_prompt: str | None = None
    person_image_base64: str
    cloth_image_base64: str
    strength: float | None = None  # пока не используем, но пробрасываем
    num_inference_steps: int | None = None
    guidance_scale: float | None = None
    seed: int | None = None


def _get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _get_pipe() -> Flux2Pipeline:
    global _pipe
    if _pipe is not None:
        return _pipe

    model_id = os.getenv("FLUX2_MODEL_ID", "diffusers/FLUX.2-dev-bnb-4bit")
    device = _get_device()
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    print(f"[flux2] loading model: {model_id} on {device} ({dtype})", flush=True)

    pipe = Flux2Pipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
    ).to(device)

    _pipe = pipe
    return _pipe


def _decode_image(b64_str: str) -> Image.Image:
    try:
        raw = base64.b64decode(b64_str)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        return img
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to decode image: {e}")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/try-on")
def try_on(req: TryOnRequest):
    """
    Ожидает JSON:
    {
      "prompt": "...",
      "negative_prompt": "...",
      "person_image_base64": "...",
      "cloth_image_base64": "...",
      "strength": 0.65,
      "num_inference_steps": 28,
      "guidance_scale": 4.0,
      "seed": 123
    }

    Возвращает:
    { "image_base64": "..." }
    """

    if not req.person_image_base64 or not req.cloth_image_base64:
        raise HTTPException(status_code=400, detail="person_image_base64 and cloth_image_base64 are required")

    # --- декодим входные картинки ---
    person_img = _decode_image(req.person_image_base64)
    cloth_img = _decode_image(req.cloth_image_base64)

    # --- промпты ---
    base_prompt = (
        req.prompt
        or os.getenv(
            "FLUX_TRYON_DEFAULT_PROMPT",
            "apply this clothing to the person, preserve identity, realistic, high quality fabric",
        )
    )

    # та самая формулировка про image 0 / image 1
    instr_prompt = (
        "Take the subject from image 0 and dress them in the outfit from image 1. "
        "Preserve the face identity, keep proportions natural, full-body shot, "
        "studio lighting, high detail."
    )

    full_prompt = f"{base_prompt}. {instr_prompt}"

    negative_prompt = (
        req.negative_prompt
        or os.getenv(
            "FLUX_TRYON_NEGATIVE",
            "blurry, deformed, extra limbs, distorted, ugly, bad quality",
        )
    )

    steps = req.num_inference_steps or int(os.getenv("FLUX_TRYON_STEPS", "28"))
    guidance = req.guidance_scale or float(os.getenv("FLUX_TRYON_GUIDANCE", "4.0"))

    device = _get_device()
    generator = torch.Generator(device=device)
    if req.seed is not None:
        generator = generator.manual_seed(req.seed)

    # strength пока не трогаем, FLUX 2 multi-reference обычно живёт без него
    # но поле в JSON оставляем, чтобы Nest мог его слать как хочет.

    with _pipe_lock:
        pipe = _get_pipe()
        try:
            out = pipe(
                prompt=full_prompt,
                negative_prompt=negative_prompt,
                image=[person_img, cloth_img],  # image[0] — человек, image[1] — одежда
                num_inference_steps=steps,
                guidance_scale=guidance,
                generator=generator,
            ).images[0]
        except Exception as e:
            print(f"[flux2] error during inference: {e}", flush=True)
            raise HTTPException(status_code=500, detail=f"Flux2 inference failed: {e}")

    buf = io.BytesIO()
    out.save(buf, format="PNG")
    out_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    # ВАЖНО: имя ключа ДОЛЖНО быть image_base64
    return {"image_base64": out_b64}
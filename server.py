from fastapi import FastAPI
from pydantic import BaseModel
from diffusers import DiffusionPipeline
import torch
import imageio
import uuid
import os
import time

app = FastAPI()

# Загружаем модель (только при старте)
print("🚀 Загрузка модели...")
pipe = DiffusionPipeline.from_pretrained(
    "damo-vilab/text-to-video-ms-1.7b",
    torch_dtype=torch.float16
)
pipe.enable_model_cpu_offload()
print("✅ Модель готова")

class GenerateRequest(BaseModel):
    prompt: str
    model: str = "lite"  # lite / standard / pro

@app.post("/generate")
def generate(req: GenerateRequest):
    temp_file = f"/tmp/{uuid.uuid4()}.mp4"
    
    try:
        # Генерация видео
        frames = pipe(
            req.prompt,
            num_frames=16,
            guidance_scale=9,
            num_inference_steps=25
        ).frames[0]
        
        # Сохраняем
        imageio.mimsave(temp_file, frames, fps=6)
        
        # Для Render нужно отдать файл через response
        from fastapi.responses import FileResponse
        return FileResponse(temp_file, media_type='video/mp4')
    
    except Exception as e:
        return {"error": str(e)}

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": pipe is not None}

import torch
from fastapi import FastAPI
from pydantic import BaseModel
from model import MiniGPT

app = FastAPI(title="MiniPocket API")

# Model Load பண்றது
ckpt = torch.load("checkpoints/minipocket.pt", map_location="cpu")
chars = ckpt["chars"]
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}
model = MiniGPT(**ckpt["config"])
model.load_state_dict(ckpt["model_state"])
model.eval()

class GenReq(BaseModel):
    prompt: str
    max_tokens: int = 100
    temperature: float = 0.8
    top_k: int = 40

@app.get("/")
def root():
    return {"name": "MiniPocket", "status": "ok"}

# 👇 புதுசா சேர்க்கப்பட்ட UptimeRobot-க்கான Health Check Endpoint
@app.api_route("/health", methods=["GET", "HEAD"])
def health_check():
    return {"status": "healthy"}

@app.post("/generate")
def generate(req: GenReq):
    idx = torch.tensor([[stoi.get(c, 0) for c in req.prompt]], dtype=torch.long)
    with torch.no_grad():
        out = model.generate(idx, max_new_tokens=req.max_tokens,
                             temperature=req.temperature, top_k=req.top_k)
    return {"output": "".join(itos[i] for i in out[0].tolist())}

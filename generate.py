import torch, sys
from model import MiniGPT

def main():
    ckpt = torch.load("checkpoints/minipocket.pt", map_location="cpu")
    chars = ckpt["chars"]
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for i, c in enumerate(chars)}

    model = MiniGPT(**ckpt["config"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    prompt = sys.argv[1] if len(sys.argv) > 1 else "Hello"
    max_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 200

    idx = torch.tensor([[stoi.get(c, 0) for c in prompt]], dtype=torch.long)
    with torch.no_grad():
        out = model.generate(idx, max_new_tokens=max_tokens, temperature=0.8, top_k=40)
    print("".join(itos[i] for i in out[0].tolist()))

if __name__ == "__main__":
    main()
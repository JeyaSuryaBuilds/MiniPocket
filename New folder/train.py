import os, json, time
import torch
from model import MiniGPT

BLOCK_SIZE = 128
BATCH_SIZE = 32
N_EMBD = 128
N_HEAD = 4
N_LAYER = 4
DROPOUT = 0.1
MAX_ITERS = 3000
EVAL_INTERVAL = 500
LR = 3e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT_DIR = "checkpoints"

def main():
    os.makedirs(CKPT_DIR, exist_ok=True)
    with open("data/combined.txt", "r", encoding="utf-8") as f:
        text = f.read()
    with open("tokenizer/char_vocab.json", "r", encoding="utf-8") as f:
        vocab = json.load(f)
    chars = vocab["chars"]
    stoi = {c: i for i, c in enumerate(chars)}
    vocab_size = len(chars)

    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]
    print(f"Vocab: {vocab_size}, Train: {len(train_data)}, Val: {len(val_data)}")

    def get_batch(split):
        d = train_data if split == "train" else val_data
        ix = torch.randint(len(d) - BLOCK_SIZE, (BATCH_SIZE,))
        x = torch.stack([d[i:i + BLOCK_SIZE] for i in ix])
        y = torch.stack([d[i + 1:i + BLOCK_SIZE + 1] for i in ix])
        return x.to(DEVICE), y.to(DEVICE)

    model = MiniGPT(vocab_size, N_EMBD, N_HEAD, N_LAYER, BLOCK_SIZE, DROPOUT).to(DEVICE)
    print(f"Params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    @torch.no_grad()
    def estimate_loss():
        model.eval()
        out = {}
        for split in ["train", "val"]:
            losses = torch.zeros(20)
            for i in range(20):
                X, Y = get_batch(split)
                _, loss = model(X, Y)
                losses[i] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    t0 = time.time()
    for it in range(MAX_ITERS):
        if it % EVAL_INTERVAL == 0 or it == MAX_ITERS - 1:
            losses = estimate_loss()
            print(f"iter {it}: train {losses['train']:.4f}, val {losses['val']:.4f}")
        xb, yb = get_batch("train")
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    print(f"⏱ Done in {time.time() - t0:.1f}s")

    torch.save({
        "model_state": model.state_dict(),
        "config": {"vocab_size": vocab_size, "n_embd": N_EMBD, "n_head": N_HEAD,
                   "n_layer": N_LAYER, "block_size": BLOCK_SIZE},
        "chars": chars,
    }, os.path.join(CKPT_DIR, "minipocket.pt"))
    print("✅ Saved checkpoints/minipocket.pt")

if __name__ == "__main__":
    main()
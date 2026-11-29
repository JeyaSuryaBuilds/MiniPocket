import os, json

DATA_DIR = "data/raw"
OUT_FILE = "data/combined.txt"
VOCAB_FILE = "tokenizer/char_vocab.json"

def main():
    files = ["tamil.txt", "english.txt", "tanglish.txt"]
    texts = []
    for f in files:
        p = os.path.join(DATA_DIR, f)
        if not os.path.exists(p):
            print(f"⚠️  Missing: {p} - skipping")
            continue
        with open(p, "r", encoding="utf-8") as fh:
            t = fh.read()
        print(f"✅ {f}: {len(t)} chars")
        texts.append(t)

    if not texts:
        raise SystemExit("❌ No data files found in data/raw/")

    combined = "\n\n".join(texts)
    os.makedirs("data", exist_ok=True)
    with open(OUT_FILE, "w", encoding="utf-8") as fh:
        fh.write(combined)
    print(f"📦 Combined: {len(combined)} chars → {OUT_FILE}")

    chars = sorted(set(combined))
    os.makedirs("tokenizer", exist_ok=True)
    with open(VOCAB_FILE, "w", encoding="utf-8") as fh:
        json.dump({"chars": chars, "vocab_size": len(chars)}, fh, ensure_ascii=False, indent=2)
    print(f"🔤 Vocab size: {len(chars)} → {VOCAB_FILE}")

if __name__ == "__main__":
    main()
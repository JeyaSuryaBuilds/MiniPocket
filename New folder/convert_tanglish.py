import json

SRC = "data/raw/tanglish_raw/tanglish_corpus.jsonl"
DST = "data/raw/tanglish.txt"
MAX_BYTES = 250_000   # ~250KB போதும்

def main():
    texts = []
    total = 0
    with open(SRC, "r", encoding="utf-8") as f:
        for line in f:
            if total >= MAX_BYTES:
                break
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            # field name-ஐ Step 1 output-க்கு ஏற்ப மாத்துங்க
            t = obj.get("text") or obj.get("sentence") or obj.get("tamil") or ""
            t = t.strip()
            if not t:
                continue
            texts.append(t)
            total += len(t.encode("utf-8"))

    with open(DST, "w", encoding="utf-8") as f:
        f.write("\n".join(texts))

    print(f"✅ Saved {len(texts)} lines / {total:,} bytes → {DST}")

if __name__ == "__main__":
    main()
import os

def take_sample(src, dst, max_bytes=400_000):
    with open(src, "rb") as f:
        raw = f.read(max_bytes)
    # last incomplete char-ஐ cut பண்ண (UTF-8 safe)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("utf-8", errors="ignore")
    with open(dst, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"✅ {dst}: {len(text):,} chars")

take_sample("data/raw/tamil.txt", "data/raw/tamil_sample.txt", 400_000)
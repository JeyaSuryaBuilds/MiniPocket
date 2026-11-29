# MiniPocket — சின்ன LLM, பாக்கெட்டுக்குள்

A tiny character-level GPT trained on Tamil + English + Tanglish.
Runs on CPU. Deployed on Render.

**Disclaimer:** This is a learning project, not related to any malware.

## Train
1. Add `data/raw/tamil.txt`, `english.txt`, `tanglish.txt`
2. `pip install -r requirements.txt`
3. `python prepare_data.py`
4. `python train.py`
5. `python generate.py "vanakkam"`

## Deploy
Push `checkpoints/minipocket.pt` + all files to GitHub → Render auto-deploys.
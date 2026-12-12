import random
import sys
import time

import httpx
import pandas as pd

MODE = sys.argv[1] if len(sys.argv) > 1 else "normal"

SHORT = [
    "WASHINGTON The Senate voted on Tuesday to approve a spending bill after weeks of negotiations between party leaders.",
    "BREAKING you will not believe what the media is hiding from you about this secret plot share before they delete it",
    "The central bank held interest rates steady on Wednesday and said inflation had eased slightly over the past quarter.",
    "Shocking video proves everything they told you is a lie and patriots must wake up and spread this message now",
]

if MODE == "normal":
    # Real articles from the training data: should look "healthy"
    texts = pd.read_csv("data/processed.csv")["content"].sample(300).tolist()
else:
    # Short snippets: very different from long news articles, so drift rises
    texts = SHORT

print(f"mode={MODE}, average words per text: {sum(len(t.split()) for t in texts) / len(texts):.0f}")

for i in range(200):
    text = random.choice(texts)
    r = httpx.post("http://localhost:8000/predict", json={"text": text}, timeout=10)
    print(i, r.status_code, r.json())
    time.sleep(random.uniform(0.05, 0.4))
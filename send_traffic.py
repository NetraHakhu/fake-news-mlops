import random
import time

import httpx

SAMPLES = [
    "WASHINGTON The Senate voted on Tuesday to approve a spending bill after weeks of negotiations between party leaders.",
    "BREAKING you will not believe what the media is hiding from you about this secret plot share before they delete it",
    "The central bank held interest rates steady on Wednesday and said inflation had eased slightly over the past quarter.",
    "Shocking video proves everything they told you is a lie and patriots must wake up and spread this message now",
]

for i in range(200):
    text = random.choice(SAMPLES)
    r = httpx.post("http://localhost:8000/predict", json={"text": text}, timeout=10)
    print(i, r.status_code, r.json())
    time.sleep(random.uniform(0.05, 0.4))
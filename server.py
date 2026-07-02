# ============================================================
# THE EMBEDDING SERVER
# File location: embedding_server/server.py
#
# This is a small Python web server that runs the embedding
# model locally. Your Next.js app sends it text, it sends back
# a 768-number vector representing that text's meaning.
#
# Nobody using Lekha ever sees or downloads this. It runs
# quietly on your machine (or later, your production server)
# in the background.
# ============================================================

from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import uvicorn

app = FastAPI()

# This loads the model ONCE when the server starts.
# First startup will download the model (~1GB) — this happens
# only once, ever. After that it's cached locally and starts fast.
print("Loading embedding model... this may take a minute the first time.")
model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')
print("Model loaded. Server ready.")

class EmbedRequest(BaseModel):
    text: str

@app.post("/embed")
def embed(request: EmbedRequest):
    vector = model.encode(request.text)
    return {"embedding": vector.tolist()}

@app.get("/health")
def health():
    return {"status": "ok"}

# ============================================================
# THIS PART WAS MISSING — it's what actually starts the server
# and makes it listen for requests on port 8000.
# Without this, the script loads the model, prints "ready",
# and then just exits immediately (which is why it looked like
# it "crashed" — it wasn't crashing, it just had nothing left
# to do after this point).
# ============================================================
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
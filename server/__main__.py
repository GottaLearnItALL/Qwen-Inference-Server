"""Start the inference server: uv run python -m server

HOST and PORT come from the environment (defaults 127.0.0.1:8000).
"""
import os

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "server.async_server:app",
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8000")),
    )

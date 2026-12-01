"""Entry point for `python app.py` (Hugging Face Spaces) and `uvicorn app:app` (Procfile).
The API itself lives in server/app.py."""

from server.app import app, main

__all__ = ["app", "main"]

if __name__ == "__main__":
    main()

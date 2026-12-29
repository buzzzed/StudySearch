"""Entry point kept at the root so existing hosts can still start `uvicorn studytool:app`."""
from studysearch.studytool import app  # noqa: F401

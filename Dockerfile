FROM python:3.11-slim
WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE=/opt/fastembed \
    DB_PATH=/data/studysearch.db

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake the local embedding model into the image so the first search after a deploy does not download anything.
# If this step cannot reach the network the build still succeeds; search then downloads it on first use or, failing that,
# falls back to keyword search.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='/opt/fastembed')" \
    || echo "embedding model not pre-downloaded"

COPY studytool.py ingest.py retrieval.py llm.py rag.py mailer.py manage.py ap_units.py ./
COPY index.html landing.html shared.html ./

RUN mkdir -p /data
VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s CMD python -c "import urllib.request,os;urllib.request.urlopen('http://127.0.0.1:%s/api/health' % os.getenv('PORT','8000'))" || exit 1
CMD uvicorn studytool:app --host 0.0.0.0 --port ${PORT:-8000}

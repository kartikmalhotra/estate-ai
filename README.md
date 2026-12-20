# Estate AI

A small FastAPI service for managing real estate listings and searching them through a chat-style endpoint. Chat uses a local Ollama model; property facts come from the SQLite listing database.

## Run locally

From this directory:

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

The API docs are available at `http://127.0.0.1:8000/docs`. SQLite data is stored in `estate.db` in this directory.
The customer interface is available at `http://127.0.0.1:8000/`.

## Local language model

Install Ollama, then download the default model and start the local Ollama service:

```sh
ollama pull llama3.2
ollama serve
```

Keep Ollama running in a terminal (or use its desktop app), then start Estate AI in another terminal. Chat calls Ollama at `http://127.0.0.1:11434/api/chat`; it makes no cloud model requests and needs no API key. Set `OLLAMA_MODEL` to another installed model or `OLLAMA_HOST` to use a different local Ollama address. `OLLAMA_TIMEOUT` sets the request timeout in seconds (default `120`).

## API

- `GET /health` checks that the service is running.
- `POST /properties` adds a listing. Required fields: `title`, `location`, `price`, `bedrooms`, `bathrooms`, and `area_sqft`.
- `GET /properties` lists available properties. Optional query filters: `location`, `max_budget`, `bedrooms` (minimum), and `property_type`.
- `GET /properties/{id}` returns listing details, including unavailable listings.
- `POST /chat` accepts `{"message":"Looking for a 2 bedroom home in Pune under ₹1 crore"}` and returns matching listings plus the parsed filters.

The Haven interface is served by the API and includes a responsive chat/search page, starter prompts, listing cards, and a browser-local shortlist toggle. The browser sends recent chat turns so the local model can refine the search conversationally.

Prices use the same numeric currency units as the listing data. The chat parser recognizes common Indian budget units (lakh/crore) and K/M suffixes.

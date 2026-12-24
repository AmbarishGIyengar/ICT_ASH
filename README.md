# ICT Engine

Reads NIFTY candles on three timeframe layers (swing, intraday and scalp), applies rule-based ICT (Smart Money Concepts) market-structure logic, and shows the result on a dashboard.

By default it runs on generated sample candles, so it needs no broker account. This is an experiment, not investment advice, and it places no orders.

## Run it

```bash
pip install -r requirements.txt
cd backend
uvicorn app:app
```

Then open http://127.0.0.1:8000/ui/ for the dashboard, or http://127.0.0.1:8000/docs for the API.

Or with Docker:

```bash
docker build -t ict-engine .
docker run -p 127.0.0.1:8000:8000 ict-engine
```

## Layout

| Folder | What's in it |
|---|---|
| `backend/app.py`, `runner.py` | The FastAPI app, and the loop that runs the engine every few seconds |
| `backend/engine.py` | The engine for one timeframe pair |
| `backend/core/` | The rules: bias, liquidity, order blocks, state machine, confidence, and combining the layers |
| `backend/adapters/` | Where candles come from: generated samples, or Angel One |
| `backend/tests/` | Tests |
| `frontend/` | The dashboard: plain HTML, CSS and JavaScript |
| `archive/` | Older modules the app doesn't use |

## Live data

The dashboard can switch to live Angel One prices if you enter SmartAPI credentials. They are saved in plain text in `angel_one_credentials.txt`, outside this folder. Set `ICT_CREDENTIALS_PATH` to change where.

The API has no login, so keep it on your own machine and don't expose the port to the internet.

## Tests

```bash
cd backend
pytest
```

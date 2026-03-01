# ICT Engine — Frontend

Simple static frontend that calls the backend `/analyze` endpoint and displays JSON.

Run the backend (from workspace root):

```bash
uvicorn backend.app:app --reload --host 0.0.0.0 --port 8000
```

Then open the frontend in a browser by serving the `frontend/` folder (examples):

```bash
# from workspace root
python -m http.server --directory frontend 8080
# open http://localhost:8080
```

Notes:
- The backend `app.py` has CORS enabled for development. Adjust in production.
- `/analyze` may return an error if the engine lacks data; the frontend will display that error.

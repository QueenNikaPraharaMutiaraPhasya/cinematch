import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from fastapi.testclient import TestClient

from backend.app.main import app

df = pd.read_csv("neg_candidates.csv")
rows = []

with TestClient(app) as client:
    for r in df.itertuples():
        query = r.context[:1000]
        resp = client.post(
            "/recommend",
            json={"query": query, "k": 90, "n": 10, "show_neighbors": 1},
        )
        excluded = [e["title"] for e in resp.json().get("excluded_movies", [])]
        rows.append(
            {"conversation_id": r.conversation_id, "excluded": "; ".join(excluded), "query": query}
        )
        print(r.conversation_id, "| EXCLUDED:", excluded)

pd.DataFrame(rows).to_csv("k30_negcands_results.csv", index=False)
print("Tersimpan: k30_negcands_results.csv")
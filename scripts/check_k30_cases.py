import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import pandas as pd
from fastapi.testclient import TestClient

from backend.app.main import app

IDS = [890, 5659, 3646, 6067]
df = pd.read_csv("data/processed/conversations.csv")

with TestClient(app) as client:
    for cid in IDS:
        row = df[df.conversation_id == cid].iloc[0]
        query = row.context[:1000]
        r = client.post(
            "/recommend",
            json={"query": query, "k": 90, "n": 10, "show_neighbors": 10},
        )
        data = r.json()
        print("=" * 70)
        print("ID", cid, "| HTTP", r.status_code)
        print("QUERY:", query[:300].replace("\n", " "))
        print("EXCLUDED:", json.dumps(data.get("excluded_movies"), ensure_ascii=False))
        print("TOP:", [x["title"] for x in data.get("recommendations", [])])
import re
import sys
from pathlib import Path
from collections import defaultdict

# agar folder cinematch (induk dari scripts) ikut dicari Python
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from backend.app.services.nb import load_data
except Exception as e:
    raise SystemExit(f"Gagal import load_data: {e!r}")

data = load_data("train")

clean = defaultdict(set)  # judul bersih -> kumpulan movie_id
for conv in data.items:
    for movie_id, title in conv:
        t = re.sub(r"\s*\(\d{4}\)\s*$", "", str(title)).strip().lower()
        clean[t].add(str(movie_id))

def usable(t):
    letters = sum(ch.isalpha() for ch in t)
    return letters >= 5 and not t.replace(" ", "").isdigit()

phrases = [
    "give me a different superhero movie",
    "I hate superhero movies",
    "I want a scary movie",
    "I like funny comedies",
    "I want a family movie with good humor",
    "something less scary",
    "a good crime movie",
]

for ph in phrases:
    low = ph.lower()
    hits = [t for t in clean
            if usable(t) and re.search(r"(?<!\w)" + re.escape(t) + r"(?!\w)", low)]
    print(f"\n{ph!r}")
    if not hits:
        print("   (tidak ada judul cocok)")
    for t in sorted(hits, key=len, reverse=True):
        print(f"   cocok: {t!r}  id={sorted(clean[t])}")
# scripts/time_absa.py
# Mengukur BIAYA model ABSA di laptop ini (bukan akurasi):
# waktu muat, memori proses, dan waktu per pasangan (klausa, judul).
# Tidak mengubah kode produksi dan tidak menyentuh data evaluasi.
#
# Cara pakai (dari folder cinematch, .venv aktif):
#   python scripts/time_absa.py

import os
import time

MODEL = "yangheng/deberta-v3-base-absa-v1.1"

PAIRS = [
    ("I didn't like La La Land (2016)", "La La Land"),
    ("Baywatch (2017) was not what I was looking for", "Baywatch"),
    ("I would like something to keep my nieces occupied that does not include Frozen (2013)", "Frozen"),
    ("not like Forrest Gump (1994)", "Forrest Gump"),
    ("I really liked Oldboy (2013) quite good", "Oldboy"),
    ("something like Inception (2010)", "Inception"),
    ("The Ring (1998) was very scary and I loved it", "The Ring"),
    ("I loved Bridesmaids (2011) and Office Christmas Party (2016)", "Bridesmaids"),
]


def rss_mb():
    try:
        import psutil

        return psutil.Process(os.getpid()).memory_info().rss / 1e6
    except Exception:
        return None


t0 = time.time()
from transformers import pipeline  # noqa: E402

clf = pipeline("text-classification", model=MODEL, device=-1)
t_load = time.time() - t0
print(f"Waktu muat model: {t_load:.1f} detik")

mem = rss_mb()
print(f"Memori proses setelah muat: {mem:.0f} MB" if mem else "Memori: pasang psutil untuk melihatnya (pip install psutil)")

# pemanasan agar waktu pertama tidak ikut terhitung
clf(PAIRS[0][0], text_pair=PAIRS[0][1])

times = []
print()
for sentence, target in PAIRS:
    t = time.time()
    out = clf(sentence, text_pair=target)
    dt = time.time() - t
    times.append(dt)
    res = out[0] if isinstance(out, list) else out
    print(f"{target:<14} -> {res['label']:<9} {res['score']:.2f}  ({dt * 1000:.0f} ms)")

print()
print(f"Rata-rata per pasangan: {sum(times) / len(times) * 1000:.0f} ms")
print(f"Terlama: {max(times) * 1000:.0f} ms")
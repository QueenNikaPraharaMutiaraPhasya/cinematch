# backend/tests/test_like_cap.py
"""Prioritas film Like dibatasi setengah k. Data SINTETIS."""

import numpy as np

from backend.app.services.nb import NBData, find_neighbors


def _data():
    # similarity terhadap query [1, 0] menurun dari baris 0 ke baris 7
    angles = np.linspace(0.0, 1.4, 8)
    emb = np.stack([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)
    return NBData(
        emb=emb,
        conv_ids=[f"c{i}" for i in range(8)],
        contexts=[""] * 8,
        items=[[("1", "Film")]] * 8,
    )


def _rows(k, liked):
    return [n.row for n in find_neighbors([1.0, 0.0], _data(), k, prioritize_rows=liked)]


def test_prioritas_paling_banyak_setengah_k():
    # 4 percakapan Like paling tidak mirip; hanya 2 yang didahulukan.
    assert _rows(4, {4, 5, 6, 7}) == [4, 5, 0, 1]


def test_like_sedikit_tetap_diprioritaskan_semua():
    assert _rows(4, {7}) == [7, 0, 1, 2]


def test_percakapan_like_yang_memang_mirip_tetap_boleh_masuk():
    assert _rows(4, {0, 1, 2, 3}) == [0, 1, 2, 3]


def test_k_satu_tetap_menghormati_like():
    assert _rows(1, {5}) == [5]

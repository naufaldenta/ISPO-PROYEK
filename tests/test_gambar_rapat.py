"""Gambar rapat untuk AI pemeriksa alarm: pemilihan frame, potongan di sekitar orang, dan jaminan kepala tersamarkan."""
import cv2
import numpy as np
import pytest

from sahabat import ai_verifikasi, anonim
from sahabat.ai_verifikasi import LEBAR_RAPAT, N_RAPAT, siapkan_frame, siapkan_rapat

L, T = 640, 480


@pytest.fixture(autouse=True)
def tanpa_pendeteksi_wajah(monkeypatch):
    monkeypatch.setattr(anonim, "wajah_tersisa", lambda gambar, skala=1.0: [])


def orang(i, x, y=120.0):
    """Badan setinggi 240 piksel: kepala di sekitar (x, y), bahu selebar 60."""
    kp = [[x, y], [x - 6, y - 6], [x + 6, y - 6], [x - 12, y], [x + 12, y], [x - 30, y + 40], [x + 30, y + 40]]
    kp += [[x + (-20 if j % 2 else 20), y + 60 + j * 18] for j in range(10)]
    return {"id": i, "kp": kp, "conf": [0.9] * 17}


def gambar():
    papan = np.indices((T, L)).sum(axis=0) // 4 % 2 * 255
    return cv2.imencode(".jpg", np.repeat(papan[..., None].astype(np.uint8), 3, 2), [1, 95])[1].tobytes()


def rekam(posisi, t0=-2.0, t1=0.4, jeda=0.1):
    """posisi(t) -> daftar orang pada waktu t."""
    j = gambar()
    return [(round(t, 2), j, {"orang": posisi(t), "ukuran": [L, T]}) for t in np.arange(t0, t1, jeda)]


def buka(b):
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)


def test_ten_dense_frames_are_cut_around_the_people_and_kept_small():
    out = siapkan_rapat(rekam(lambda t: [orang(1, 250), orang(2, 350)]), 0.0)
    assert len(out) == N_RAPAT == 10
    h, w = buka(out[0]).shape[:2]
    assert max(h, w) <= LEBAR_RAPAT == 448 and w / h < 0.95                # potongan tegak di sekitar dua orang, bukan 4:3 utuh


def test_dense_frames_cover_the_strike_from_before_until_just_after_the_alarm():
    waktu = [round(-2.0 + 0.1 * k, 2) for k in range(50)]
    dipakai = [waktu[i] for i in ai_verifikasi.pilih_indeks(waktu, 0.0, N_RAPAT, 1.5, 0.3)]
    assert dipakai[0] == -1.5 and dipakai[-1] == 0.3 and max(np.diff(dipakai)) <= 0.21


def test_a_hidden_person_makes_the_frame_unsafe_until_they_are_seen_again():
    def posisi(t):                                                         # orang 3 tertutup sejak -1,0 dtk, tidak keluar gambar
        return [orang(1, 200), orang(2, 440)] + ([orang(3, 320)] if t < -1.0 else [])
    out = siapkan_rapat(rekam(posisi), 0.0)
    assert 1 <= len(out) <= 5                                              # hanya sampai 0,5 dtk sesudah terakhir terlihat
    assert len(siapkan_frame(rekam(posisi), 0.0, n=10)) < 10               # pindai berkala memakai jaminan yang sama


def test_a_new_id_on_the_same_head_or_leaving_the_picture_does_not_block_frames():
    ganti = siapkan_rapat(rekam(lambda t: [orang(1, 200), orang(2 if t < -1.0 else 9, 440)]), 0.0)
    keluar = siapkan_rapat(rekam(lambda t: [orang(1, 200), orang(2, 330)] + ([orang(3, 625)] if t < -1.0 else [])), 0.0)
    assert len(ganti) == 10 and len(keluar) == 10


def test_heads_seen_half_a_second_around_are_masked_too(monkeypatch):
    kotak = []
    monkeypatch.setattr(anonim, "pikselkan", lambda f, box: kotak.append(box))
    siapkan_frame(rekam(lambda t: [orang(1, 300 + 100 * t)]), 0.0, n=1)
    pusat = [(b[0] + b[2]) / 2 for b in kotak]
    assert min(pusat) < 300 + 100 * -1.5 + 1 and max(pusat) - min(pusat) >= 40   # jejak kepala, bukan satu titik


def test_a_face_the_skeleton_model_missed_is_pixelated_before_sending(monkeypatch):
    rekaman = rekam(lambda t: [orang(1, 250), orang(2, 350)])
    polos = buka(siapkan_frame(rekaman, 0.0, n=1)[0])
    monkeypatch.setattr(anonim, "wajah_tersisa", lambda g, skala=1.0: [(500.0, 300.0, 540.0, 350.0)])
    aman = buka(siapkan_frame(rekaman, 0.0, n=1)[0])
    assert polos[305:345, 505:535].std() > 60 and aman[305:345, 505:535].std() < 40
    assert abs(int(polos[60, 600].sum()) - int(aman[60, 600].sum())) < 60       # bagian lain tidak berubah


def test_no_people_or_a_head_without_points_is_never_sent():
    tanpa_kepala = {**orang(1, 300), "conf": [0.0] * 11 + [0.9] * 6}
    assert siapkan_rapat(rekam(lambda t: []), 0.0) == []
    assert siapkan_rapat(rekam(lambda t: [orang(2, 200), tanpa_kepala]), 0.0) == []
    assert siapkan_rapat([], 0.0) == []


def test_a_half_hidden_head_is_covered_generously_above_the_shoulders():
    p = orang(3, 320)
    yakin = anonim._kepala_luar(p)
    ragu = anonim._kepala_luar({**p, "kp": [[x, y + 45] for x, y in p["kp"][:5]] + p["kp"][5:], "conf": [0.4] * 5 + [0.9] * 12})
    assert ragu[1] < 95 and ragu[0] <= yakin[0] and ragu[2] >= yakin[2] and ragu[3] >= 160      # titik wajah meleset ke dada, kepala asli tetap tertutup


def tak_terbaca(i, x, y):
    """Orang yang ditemukan, tetapi tidak satu pun titiknya yakin (mis. terpotong tepi gambar)."""
    return {**orang(i, x, y), "conf": [0.1] * 17}


def test_a_person_without_a_readable_head_is_covered_whole_instead_of_losing_the_picture():
    hantu = tak_terbaca(3, 610, 200.0)
    r = rekam(lambda t: [orang(1, 200), orang(2, 300), hantu])
    out = siapkan_rapat(r, 0.0)
    assert len(out) == N_RAPAT
    i = len(r) // 2
    asli, aman = buka(r[i][1]), anonim.samarkan_sekitar(r, i)
    for daerah in ((slice(150, 440), slice(560, 640)),):                   # kepala sampai kaki, termasuk ruang di atas kepalanya
        assert aman[daerah].std() < 0.25 * asli[daerah].std()
    assert (aman[250:400, 180:330] == asli[250:400, 180:330]).mean() > 0.95     # badan dua orang yang dinilai tetap terlihat


def test_a_picture_is_refused_when_covering_that_person_would_hide_the_others():
    assert siapkan_rapat(rekam(lambda t: [orang(1, 200), orang(2, 300), tak_terbaca(3, 300, 130.0)]), 0.0) == []


def test_a_person_with_no_usable_position_still_blocks_the_picture():
    kosong = {"id": 3, "kp": [[0, 0]] * 17, "conf": [0.0] * 17}
    assert siapkan_rapat(rekam(lambda t: [orang(1, 200), orang(2, 300), kosong]), 0.0) == []


def test_a_headless_person_seen_for_a_moment_does_not_block_the_pictures_around_it():
    def posisi(t):                                                         # muncul di satu gambar saja, tepat di atas dua orang yang dinilai
        return [orang(1, 200), orang(2, 300)] + ([tak_terbaca(3, 300, 130.0)] if abs(t + 0.5) < 0.05 else [])
    assert len(siapkan_rapat(rekam(posisi), 0.0)) >= N_RAPAT - 1

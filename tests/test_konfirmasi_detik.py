"""Konfirmasi "k dari n" dalam detik: sama persis pada 10 penilaian per detik, dan tidak terlambat saat server hanya sanggup separuhnya."""
import dataclasses

import numpy as np
import pytest

from sahabat.alarm import AlarmManager
from sahabat.config import Config
from sahabat.konfirmasi import SuaraKonfirmasi
from sahabat.violence import PairScore

DETIK = dataclasses.replace(Config(), konfirmasi_detik=True)


def putar(cfg, nilai, hz, pasangan=lambda i: True):
    m, bunyi = AlarmManager(cfg), []
    for i, p in enumerate(nilai):
        bunyi += [round(e.t, 3) for e in m.tick(i / hz, [], [PairScore((1, 2), float(p))] if pasangan(i) else [], {1: "full", 2: "full"})]
        if i % 25 == 24:
            m.acknowledge(i / hz)
    return bunyi


@pytest.mark.parametrize("benih", range(30))
def test_sama_persis_dengan_k_dari_n_pada_10_per_detik(benih):
    acak = np.random.default_rng(benih)
    nilai, ada = acak.random(300) ** 0.35, acak.random(300) > 0.15
    lama = putar(Config(), nilai, 10, lambda i: ada[i])
    assert lama == putar(DETIK, nilai, 10, lambda i: ada[i]) and lama                    # pasangan yang sempat hilang ikut diuji


@pytest.mark.parametrize("hz, batas", [(15, 0.65), (7, 0.75), (5, 0.65), (3, 0.7)])
def test_pukulan_satu_detik_menyala_pada_laju_berapa_pun(hz, batas):
    nilai = [0.1] * hz + [0.95] * hz + [0.1] * hz
    bunyi = putar(DETIK, nilai, hz)
    assert bunyi and bunyi[0] - 1.0 <= batas


def test_aturan_jumlah_melewatkan_pukulan_yang_sama_di_server_lambat():
    assert putar(Config(), [0.1] * 5 + [0.95] * 5 + [0.1] * 5, 5) == []


@pytest.mark.parametrize("hz", [15, 10, 7, 5, 3, 2])
def test_satu_penilaian_tinggi_tidak_pernah_cukup(hz):
    assert putar(DETIK, ([0.95] + [0.1] * (2 * hz)) * 4, hz) == []


def test_kamera_tersendat_lama_tidak_membuat_satu_penilaian_dihitung_panjang():
    s = SuaraKonfirmasi(6, 10, True)
    s.tambah(0.0, 0.1, True)
    s.tambah(30.0, 30.0, True)
    assert not s.cukup()                                                                 # yang lama terbuang, yang baru dibatasi 0,4 detik


def test_jatuh_tiga_dari_lima_sama_pada_10_dan_cukup_dua_pada_5_per_detik():
    for tanda in np.random.default_rng(1).random((200, 12)) > 0.5:
        a, b = SuaraKonfirmasi(3, 5, False), SuaraKonfirmasi(3, 5, True)
        for i, v in enumerate(tanda):
            a.tambah(i / 10, 0.1, v)
            b.tambah(i / 10, 0.1, v)
            assert a.cukup() == b.cukup() and a.terakhir == b.terakhir
    s = SuaraKonfirmasi(3, 5, True)
    s.tambah(0.0, 0.2, True)
    assert not s.cukup()
    s.tambah(0.2, 0.2, True)
    assert s.cukup()

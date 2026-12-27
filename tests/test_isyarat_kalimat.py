"""Isyarat bullying: menentukan KAPAN teks dibaca pemeriksa, tidak pernah membunyikan peringatan sendiri."""
import base64
import io
import wave

import numpy as np
import pytest

from cloud import ai_suara
from cloud.isyarat_kalimat import ada_isyarat
from sahabat.words import tokens
from tests.test_ai_suara import CEPAT, DENGAR, bersih, buat, ucapan

EJEKAN = {CEPAT: {"kejadian": "ejekan", "keyakinan": 0.7, "alasan": "menghina fisik"},
          DENGAR: {"kejadian": "ejekan", "keyakinan": 0.8, "alasan": "nada mengejek"}}


@pytest.mark.parametrize("teks", ["badan kamu gendut banget", "mukamu jelek", "jangan temenan sama dia", "ojo dolanan karo de'e",
                                  "awas kamu nanti pulang sekolah", "sini uang jajanmu", "tak antemi kowe"])
def test_kalimat_berciri_bullying_memberi_isyarat(teks):
    assert ada_isyarat(tokens(teks))


@pytest.mark.parametrize("teks", ["", "buka halaman sepuluh", "besok ada ulangan ipa", "kantin hari ini jual bakso", "ilmu itu penting"])
def test_obrolan_biasa_tidak(teks):
    assert not ada_isyarat(tokens(teks))


def test_ejekan_dinilai_saat_itu_juga_bukan_menunggu_lima_belas_detik():
    p, palsu, jam, umum, _ = buat(EJEKAN)
    jam.t += 6
    p.dengar(ucapan(), bersih("badan kamu gendut banget"))
    assert [x["model"] for x in palsu.panggilan] == ["haiku", "gemini-dengar"] and umum[0][0] == "BULLYING VERBAL: ejekan"


def test_isyarat_saja_tidak_membunyikan_peringatan():
    p, palsu, jam, umum, _ = buat({CEPAT: {"kejadian": "bukan", "keyakinan": 0.9}})
    jam.t += 6
    p.dengar(ucapan(), bersih("kucing kamu gendut banget lucu"))
    assert len(palsu.panggilan) == 1 and umum == []
    p, palsu, jam, umum, _ = buat(EJEKAN, mode="catat")
    jam.t += 6
    p.dengar(ucapan(), bersih("badan kamu gendut banget"))
    assert palsu.panggilan == [] and umum == []


def test_isyarat_beruntun_paling_sering_tiap_lima_detik_dan_tetap_dinilai_walau_pembicara_lalu_diam():
    p, palsu, jam, _, _ = buat({CEPAT: {"kejadian": "bukan", "keyakinan": 0.9}})
    jam.t += 6
    p.dengar(ucapan(), bersih("kamu jelek"))
    for _ in range(3):
        jam.t += 1
        p.dengar(ucapan(), bersih("kamu bau"))
    assert len(palsu.panggilan) == 1
    for _ in range(40):                                          # hanya blok mikrofon, tidak ada ucapan lagi
        jam.t += 0.1
        p.penyadap(ucapan(0.1, 0.001))
    assert len(palsu.panggilan) == 2


def test_suara_yang_didengar_memuat_ucapan_pemicu_walau_pengenalnya_telat(monkeypatch):
    terkirim = []
    asli = ai_suara.wav_base64
    monkeypatch.setattr(ai_suara, "wav_base64", lambda pcm, rate=ai_suara.RATE: terkirim.append(np.array(pcm)) or asli(pcm, rate))
    p, palsu, jam, _, _ = buat(EJEKAN)
    for _ in range(300):                                         # 30 detik senyap di penyangga: ucapannya sudah lewat
        jam.t += 0.1
        p.penyadap(np.zeros(1600, np.int16))
    p.dengar(ucapan(3), bersih("badan kamu gendut banget"))
    assert np.abs(terkirim[0]).max() > 1000 and len(terkirim[0]) <= 10 * ai_suara.RATE
    with wave.open(io.BytesIO(base64.b64decode(asli(terkirim[0])))) as w:
        assert w.getnframes() == 3 * ai_suara.RATE
    for _ in range(5):
        p.dengar(ucapan(6), bersih("satu dua"))
    assert len(p._klip_ucapan()) == 10 * ai_suara.RATE           # janji ke orang tua: paling lama 10 detik


def test_ejekan_yang_sudah_diumumkan_tidak_diumumkan_lagi_oleh_ucapan_berikutnya():
    p, palsu, jam, umum, _ = buat(EJEKAN)
    jam.t += 6
    p.dengar(ucapan(), bersih("badan kamu gendut banget"))
    jam.t += 21                                                  # lewat jeda 20 detik, tetapi ejekannya masih dalam 30 detik terakhir
    p.dengar(ucapan(), bersih("besok ada ulangan ipa bab tiga"))
    teks = [x["teks"] for x in palsu.panggilan if x["model"] == "haiku"]
    assert len(teks) == 2 and "gendut" not in teks[1] and "ulangan" in teks[1]

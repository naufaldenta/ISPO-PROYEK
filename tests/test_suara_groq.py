"""Pengenal kedua di Groq: apa yang dikirim, kapan tidak dikirim, dan semua kegagalan kembali ke Whisper di server. Tanpa jaringan."""
import io
import wave

import httpx
import numpy as np
import pytest

from cloud.suara import siapkan_kirim
from cloud.suara_groq import GAGAL_MAKS, ISTIRAHAT_S, Groq, PengenalGroq, dari_env
from sahabat.speech import Heard, HeardWord

AUDIO = (0.3 * np.sin(np.arange(32000) / 8)).astype(np.float32)          # 2 detik
KATA = ("asu", "goblok")


class Lokal:
    def __init__(self, teks):
        self.teks, self.dipanggil = teks, []

    def transcribe(self, audio, prompt, language="id"):
        self.dipanggil.append((prompt, language))
        return [Heard(self.teks, tuple(HeardWord(w, 0.5) for w in self.teks.split()), 0.01, 1.1, -0.4)]


class Server:
    def __init__(self, teks="", status=200, isi=None):
        self.teks, self.status, self.isi, self.permintaan = teks, status, isi, []

    def __call__(self, request):
        self.permintaan.append((request.headers.get("authorization"), request.read()))
        if isinstance(self.status, Exception):
            raise self.status
        isi = self.isi if self.isi is not None else {"text": self.teks, "segments": [
            {"text": self.teks, "no_speech_prob": 0.01, "compression_ratio": 1.0, "avg_logprob": -0.2}]}
        return httpx.Response(self.status, json=isi)


def rakit(lokal, server, cara="saring", izin=lambda: True, clock=lambda: 0.0):
    groq = Groq("kunci-uji", cara, klien=httpx.Client(transport=httpx.MockTransport(server)), clock=clock)
    return PengenalGroq(lokal, groq, KATA, izin, siapkan_kirim)


def teks(hasil):
    return " ".join(h.text for h in hasil)


def test_saring_only_sends_suspicious_speech_and_groq_decides():
    server = Server("dasar kamu")
    bersih = Lokal("selamat pagi bu guru")
    assert teks(rakit(bersih, server).transcribe(AUDIO, "daftar kata: asu")) == "selamat pagi bu guru" and not server.permintaan
    assert teks(rakit(Lokal("dasar asu kamu"), server).transcribe(AUDIO, "daftar kata: asu")) == "dasar kamu"
    (kepala, isi), = server.permintaan
    assert kepala == "Bearer kunci-uji"
    assert b"daftar kata" not in isi and b'name="prompt"' not in isi       # petunjuk membuat model besar ikut keliru


def test_semua_sends_every_utterance_without_running_the_local_model():
    server, lokal = Server("dasar asu"), Lokal("dasar aku")
    assert teks(rakit(lokal, server, "semua").transcribe(AUDIO, "p", language="en")) == "dasar asu"
    assert not lokal.dipanggil and b"\r\n\r\nen\r\n" in server.permintaan[0][1]


def test_the_uploaded_file_is_16khz_mono_wav():
    server = Server("x")
    rakit(Lokal(""), server, "semua").transcribe(AUDIO, "")
    isi = server.permintaan[0][1]
    with wave.open(io.BytesIO(isi[isi.index(b"RIFF"):])) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()) == (16000, 1, 2, len(AUDIO))


def rusak():
    raise RuntimeError("toko rusak")


@pytest.mark.parametrize("izin", [lambda: False, rusak])
@pytest.mark.parametrize("cara", ["saring", "semua"])
def test_nothing_leaves_the_server_without_the_schools_permission(cara, izin):
    server = Server("bersih")
    assert teks(rakit(Lokal("dasar asu"), server, cara, izin).transcribe(AUDIO, "")) == "dasar asu" and not server.permintaan


def test_audio_too_quiet_to_hold_speech_is_not_sent():
    server = Server("asu")
    rakit(Lokal(""), server, "semua").transcribe(AUDIO * 0.001, "")
    assert not server.permintaan


@pytest.mark.parametrize("gagal", [dict(status=500), dict(status=429), dict(status=httpx.ReadTimeout("lama")), dict(isi={"text": "asu"}), dict(isi=[])])
@pytest.mark.parametrize("cara", ["saring", "semua"])
def test_any_failure_falls_back_to_the_local_result_and_rests(cara, gagal, capsys):
    jam = [0.0]
    server = Server(**gagal)
    p = rakit(Lokal("dasar asu"), server, cara, clock=lambda: jam[0])
    for _ in range(GAGAL_MAKS + 3):
        assert teks(p.transcribe(AUDIO, "")) == "dasar asu"
    assert len(server.permintaan) == GAGAL_MAKS                             # sesudah itu istirahat: tidak menunggu lagi
    jam[0] = ISTIRAHAT_S + 1
    p.transcribe(AUDIO, "")
    assert len(server.permintaan) == GAGAL_MAKS + 1
    keluaran = capsys.readouterr().out
    assert "kunci-uji" not in keluaran and "asu" not in keluaran


def test_it_is_off_unless_both_the_switch_and_the_key_are_set(capsys):
    assert dari_env({}) is None and dari_env({"SAHABAT_GROQ_KEY": "k"}) is None
    assert dari_env({"SAHABAT_SUARA_GROQ": "saring"}) is None and dari_env({"SAHABAT_SUARA_GROQ": "ya", "SAHABAT_GROQ_KEY": "rahasia"}) is None
    assert "rahasia" not in capsys.readouterr().out
    assert dari_env({"SAHABAT_SUARA_GROQ": " Semua ", "SAHABAT_GROQ_KEY": "k"}).cara == "semua"

"""Pengenal ucapan kedua untuk kata kasar: Whisper large-v3-turbo di Groq, TANPA petunjuk daftar kata.

Whisper base di server diberi petunjuk daftar kata kasar supaya bisa mengejanya, dan saat suara tidak jelas ia menyalin petunjuk itu.
Diukur 27 Desember 2026 pada rekaman 16 November (percakapan biasa, 281 potongan): model besar tanpa petunjuk tidak pernah menulis kata
kasar, sedangkan base dengan petunjuk memberi 16 peringatan keliru dari 71 potongan. Dengan petunjuk, model besar pun ikut keliru (13 dari
281), jadi petunjuk sengaja tidak dikirim.

JANGAN DINYALAKAN tanpa pengukuran baru. Diuji 27 Desember 2026 pada 42 umpatan sungguhan (satu pembicara, separuh ±0,5 m dan separuh ±3 m):
Whisper base memberi peringatan pada 20, cara "saring" menyisakan 4, dan "semua" 5. Model besar menulis umpatan menjadi kata biasa yang
mirip ("tolol" menjadi "tolong", "brengsek" menjadi "rengsek"). Dengan petunjuk daftar kata pun hanya 10. Karena itu bawaannya mati.

SAHABAT_SUARA_GROQ:
- kosong : mati, semua ucapan dikenali di server ini.
- saring : hanya ucapan yang dicurigai Whisper base dikirim; hasil Groq yang menentukan. Paling hemat, dan paling sedikit suara yang keluar.
- semua  : setiap ucapan dikirim. Kata yang tidak tertangkap Whisper base ikut terdengar, tetapi biayanya mengikuti ramainya ruangan.
           Persetujuan orang tua di halaman admin hanya mencakup potongan saat ada pemicu: perluas dulu teksnya sebelum memakai cara ini.

Suara hanya dikirim bila admin sekolah menyalakan AI. Groq gagal, lambat, atau penuh: hasil Whisper di server ini yang dipakai. Tidak ada
suara, teks ucapan, atau kunci yang ditulis ke disk maupun log.
"""
from __future__ import annotations

import io
import os
import time
import wave
from typing import Callable, Collection

import httpx
import numpy as np

from sahabat.config import Config
from sahabat.speech import Heard, judge

URL = "https://api.groq.com/openai/v1/audio/transcriptions"
MODEL = "whisper-large-v3-turbo"
CARA = ("saring", "semua")
RATE = 16000
TIMEOUT_S = 6.0
GAGAL_MAKS = 2                       # gagal beruntun sebanyak ini: Groq diistirahatkan supaya ucapan berikutnya tidak ikut menunggu
ISTIRAHAT_S = 60.0


def wav(audio: np.ndarray) -> bytes:
    pcm = (np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0) * 32767).astype("<i2")
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())
    return b.getvalue()


class Groq:
    """Satu untuk seluruh server: sambungan HTTP dan masa istirahat dipakai bersama."""

    def __init__(self, kunci: str, cara: str = "saring", *, model: str = MODEL, klien: httpx.Client | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.cara, self.model, self._clock = cara, model, clock
        self._klien = klien or httpx.Client(timeout=TIMEOUT_S)
        self._kepala = {"Authorization": f"Bearer {kunci}"}
        self._istirahat, self._gagal = float("-inf"), 0

    def dengar(self, audio: np.ndarray, bahasa: str) -> list[Heard] | None:
        """Segmen ucapan, atau None bila tidak ada jawaban (hasil lokal yang dipakai)."""
        if self._clock() < self._istirahat:
            return None
        try:
            r = self._klien.post(URL, headers=self._kepala, files={"file": ("ucapan.wav", wav(audio), "audio/wav")},
                                 data={"model": self.model, "language": bahasa, "temperature": "0", "response_format": "verbose_json"})
            r.raise_for_status()
            segmen = [Heard(str(s["text"]).strip(), (), float(s["no_speech_prob"]), float(s["compression_ratio"]), float(s["avg_logprob"]))
                      for s in r.json()["segments"]]
            self._gagal = 0
            return segmen
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            self._gagal += 1
            if self._gagal >= GAGAL_MAKS:
                self._istirahat = self._clock() + ISTIRAHAT_S
            print(f"[suara] Groq tidak menjawab ({type(exc).__name__}); Whisper di server yang dipakai", flush=True)
            return None


class PengenalGroq:
    """Pengenal untuk satu sumber suara: pengenal lokal + Groq. `izin()` dibaca tiap ucapan (sakelar AI milik admin sekolah)."""

    def __init__(self, lokal, groq: Groq, kata: Collection[str], izin: Callable[[], bool], siapkan: Callable[[np.ndarray], np.ndarray | None],
                 cfg: Config | None = None) -> None:
        self._lokal, self._groq, self._kata, self._izin, self._siapkan = lokal, groq, tuple(kata), izin, siapkan
        self._cfg = cfg or Config()

    def _tanya(self, audio, bahasa: str) -> list[Heard] | None:
        try:
            if not self._izin():
                return None
        except Exception:
            return None                                      # ragu: tidak mengirim apa pun
        siap = self._siapkan(audio)
        return None if siap is None else self._groq.dengar(siap, bahasa)

    def transcribe(self, audio, prompt, language="id"):
        if self._groq.cara == "semua":
            hasil = self._tanya(audio, language)
            return self._lokal.transcribe(audio, prompt, language=language) if hasil is None else hasil
        lokal = self._lokal.transcribe(audio, prompt, language=language)
        if not judge(lokal, self._kata, self._cfg, len(audio) / RATE, language).matches:
            return lokal
        hasil = self._tanya(audio, language)
        return lokal if hasil is None else hasil


def dari_env(env=os.environ) -> Groq | None:
    cara, kunci = (env.get("SAHABAT_SUARA_GROQ") or "").strip().lower(), (env.get("SAHABAT_GROQ_KEY") or "").strip()
    if not cara:
        return None
    if cara not in CARA or not kunci:
        print("[suara] SAHABAT_SUARA_GROQ diabaikan: isi 'saring' atau 'semua', dan SAHABAT_GROQ_KEY harus ada", flush=True)
        return None
    return Groq(kunci, cara)

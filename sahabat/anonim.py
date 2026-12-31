"""Menyamarkan orang di frame sebelum gambar keluar dari laptop (mis. untuk pendapat kedua dari API cloud).

Memakai titik tubuh yang sudah dihitung YOLO-pose (format overlay klip: `kp` 17x2 piksel, `conf` 17), jadi tidak ada
pendeteksi wajah tambahan. Wilayah dipikselkan (turun skala lalu naik lagi), bukan sekadar dikaburkan, supaya tidak
mudah dipulihkan.

Tingkat:
- "kepala": area kepala tiap orang (dari hidung, mata, telinga; bila tak terlihat, dikira dari bahu);
- "tubuh": seluruh area orang yang terlihat (lebih aman, gerak tetap terbaca kasar).

Untuk gambar yang dikirim ke luar dipakai `samarkan_sekitar`, yang lebih ketat dari `samarkan`:
- kepala yang terlihat sampai 0,5 detik sebelum dan sesudahnya ikut dipikselkan di tempat itu;
- orang yang menghilang di tengah gambar (tertutup orang lain) membuat gambarnya tidak dikirim, karena letak kepalanya tidak pasti;
- orang yang kepala dan bahunya tidak terbaca (mis. terpotong tepi gambar) dipikselkan seluruh badannya; bila daerah itu menutupi orang
  lain yang sedang dinilai, gambarnya tidak dikirim (AI tidak boleh membatalkan alarm karena adegannya tertutup);
- wajah yang masih ditemukan pendeteksi wajah (orang yang terlewat model kerangka) ikut dipikselkan.

Batasan jujur: orang yang tidak pernah terdeteksi model kerangka DAN wajahnya tidak ditemukan pendeteksi wajah (terlalu kecil,
buram, atau menyamping) TIDAK tersamarkan. Penyamaran ini mengurangi risiko, bukan menghapusnya.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

HEAD = (0, 1, 2, 3, 4)               # hidung, mata, telinga
SHOULDERS = (5, 6)
VISIBLE = 0.3
TINGKAT = ("kepala", "tubuh")
HEAD_MARGIN = 0.6                    # perluasan kotak kepala, sebagai pecahan ukurannya
BODY_MARGIN = 0.15
PIXEL_BLOCKS = 6                     # kotak disusutkan menjadi paling banyak ini x ini blok
SEKITAR_S = 0.5                      # kepala yang terlihat dalam selang ini ikut dipikselkan
SAMBUNG_S = 1.0                      # nomor orang berganti: nomor baru muncul paling lama sekian detik sesudah yang lama hilang
TEPI = 0.06                          # kepala sedekat ini dari tepi kiri/kanan/bawah dianggap keluar gambar, bukan tertutup
WAJAH_MARGIN = 0.35
BADAN_ATAS, BADAN_SAMPING = 0.4, 0.25  # perluasan daerah orang tanpa kepala yang terbaca, sebagai pecahan tinggi dan sisi terpanjangnya
TERTUTUP_MAKS = 0.2                  # bagian titik tubuh orang lain yang boleh ikut tertutup daerah itu
SKOR_WAJAH = 0.5                     # lebih longgar daripada pengenalan wajah: di sini lebih baik terlalu banyak yang disamarkan
SISI_WAJAH = 960                     # gambar kecil diperbesar dulu (seolah selebar ini) supaya wajah yang jauh ikut ditemukan
BERKAS_WAJAH = "face_detection_yunet_2023mar.onnx"
_wajah_kunci = threading.Lock()
_wajah: dict = {}


def _box(points: np.ndarray) -> tuple[float, float, float, float]:
    return (float(points[:, 0].min()), float(points[:, 1].min()), float(points[:, 0].max()), float(points[:, 1].max()))


def kotak_kepala(kp: np.ndarray, conf: np.ndarray) -> tuple[float, float, float, float] | None:
    """Kotak kepala, atau None bila kepala maupun bahu tidak terlihat."""
    head = kp[[i for i in HEAD if conf[i] >= VISIBLE]]
    shoulders = kp[[i for i in SHOULDERS if conf[i] >= VISIBLE]]
    reach = float(np.linalg.norm(shoulders[0] - shoulders[1])) if len(shoulders) == 2 else 0.0
    if len(head):
        x0, y0, x1, y1 = _box(head)
        size = max(x1 - x0, y1 - y0, 0.45 * reach, 8.0)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    elif reach > 0:
        cx = float(shoulders[:, 0].mean())
        cy = float(shoulders[:, 1].mean()) - 0.6 * reach          # kepala kira-kira di atas titik tengah bahu
        size = 0.9 * reach
    else:
        return None
    half = size / 2 * (1 + HEAD_MARGIN)
    return (cx - half, cy - half, cx + half, cy + half)


def kotak_tubuh(kp: np.ndarray, conf: np.ndarray) -> tuple[float, float, float, float] | None:
    seen = kp[conf >= VISIBLE]
    if len(seen) < 2:
        return None
    x0, y0, x1, y1 = _box(seen)
    pad = BODY_MARGIN * max(x1 - x0, y1 - y0, 20.0)
    return (x0 - pad, y0 - pad, x1 + pad, y1 + pad)


def pikselkan(frame: np.ndarray, box: tuple[float, float, float, float]) -> None:
    """Memikselkan satu kotak pada tempatnya."""
    h, w = frame.shape[:2]
    x0, y0 = max(0, int(np.floor(box[0]))), max(0, int(np.floor(box[1])))
    x1, y1 = min(w, int(np.ceil(box[2]))), min(h, int(np.ceil(box[3])))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    region = frame[y0:y1, x0:x1]
    small = cv2.resize(region, (min(PIXEL_BLOCKS, x1 - x0), min(PIXEL_BLOCKS, y1 - y0)), interpolation=cv2.INTER_AREA)
    frame[y0:y1, x0:x1] = cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)


def _kotak(person: dict, tingkat: str):
    kp = np.asarray(person["kp"], dtype=np.float64).reshape(17, 2)
    conf = np.asarray(person["conf"], dtype=np.float64).reshape(17)
    return (kotak_kepala if tingkat == "kepala" else kotak_tubuh)(kp, conf)


def samarkan(frame: np.ndarray, orang: list[dict], tingkat: str = "kepala") -> np.ndarray:
    """Salinan `frame` dengan tiap orang tersamarkan. `orang` berbentuk overlay klip: {"kp": ..., "conf": ...}.

    Orang di luar zona pantau ikut disamarkan. Orang tanpa titik yang cukup dilewati; hitung dengan
    `jumlah_tak_tersamarkan` bila frame seperti itu tidak boleh dikirim."""
    if tingkat not in TINGKAT:
        raise ValueError("tingkat harus salah satu dari " + ", ".join(TINGKAT))
    out = frame.copy()
    for person in orang:
        box = _kotak(person, tingkat)
        if box is not None:
            pikselkan(out, box)
    return out


def jumlah_tak_tersamarkan(orang: list[dict], tingkat: str = "kepala") -> int:
    """Berapa orang di daftar yang tidak punya titik cukup untuk disamarkan."""
    return sum(_kotak(p, tingkat) is None for p in orang)


def wajah_tersisa(gambar: np.ndarray, skala: float = 1.0) -> list[tuple[float, float, float, float]]:
    """Kotak wajah yang masih ditemukan pendeteksi wajah (YuNet). Kosong bila berkas modelnya tidak ada di komputer ini."""
    berkas = Path(os.environ.get("SAHABAT_WAJAH_DIR") or Path(__file__).resolve().parents[1] / "models" / "wajah") / BERKAS_WAJAH
    if skala != 1.0:
        gambar = cv2.resize(gambar, None, fx=skala, fy=skala, interpolation=cv2.INTER_LINEAR)
    with _wajah_kunci:                               # jaringan OpenCV tidak aman dipakai banyak utas sekaligus
        if str(berkas) not in _wajah:
            _wajah[str(berkas)] = cv2.FaceDetectorYN.create(str(berkas), "", (320, 320), SKOR_WAJAH) if berkas.is_file() else None
        detektor = _wajah[str(berkas)]
        if detektor is None:
            return []
        detektor.setInputSize((int(gambar.shape[1]), int(gambar.shape[0])))
        _, baris = detektor.detect(gambar)
    return [(x / skala, y / skala, (x + w) / skala, (y + h) / skala) for x, y, w, h in
            (tuple(float(v) for v in b[:4]) for b in (baris if baris is not None else []))]


def _kepala_luar(person: dict) -> tuple[float, float, float, float] | None:
    """Kotak kepala untuk gambar yang dikirim ke luar. Kepala yang tertutup sebagian (kurang dari 2 titik yang yakin) letaknya sering
    meleset, jadi seluruh daerah di atas bahu ikut ditutup."""
    kotak = _kotak(person, "kepala")
    kp, conf = np.asarray(person["kp"], dtype=np.float64).reshape(17, 2), np.asarray(person["conf"], dtype=np.float64).reshape(17)
    if kotak is None or (conf[list(HEAD)] >= 0.5).sum() >= 2:
        return kotak
    ukuran, bahu = kotak[2] - kotak[0], kp[[i for i in SHOULDERS if conf[i] >= VISIBLE]]
    r = max(ukuran, float(np.linalg.norm(bahu[0] - bahu[1])) if len(bahu) == 2 else 0.0)
    cx, bawah = (kotak[0] + kotak[2]) / 2, float(bahu[:, 1].max()) if len(bahu) else kotak[3]
    return (min(kotak[0], cx - 0.9 * r), min(kotak[1] - 0.5 * ukuran, bawah - 1.8 * r), max(kotak[2], cx + 0.9 * r), max(kotak[3], bawah))


def _badan_tanpa_kepala(person: dict) -> tuple[float, float, float, float] | None:
    """Daerah orang yang kepala dan bahunya tidak terbaca: semua titik perkiraan model (juga yang tidak yakin), diperluas terutama ke
    atas. None bila titiknya tidak membentuk daerah."""
    kp = np.asarray(person["kp"], dtype=np.float64).reshape(17, 2)
    kp = kp[np.isfinite(kp).all(axis=1) & (kp != 0).any(axis=1)]
    if len(kp) < 5:
        return None
    x0, y0, x1, y1 = _box(kp)
    if max(x1 - x0, y1 - y0) < 8:
        return None
    sisi = BADAN_SAMPING * max(x1 - x0, y1 - y0)
    return (x0 - sisi, y0 - max(BADAN_ATAS * (y1 - y0), sisi), x1 + sisi, y1 + sisi)


def _tertutup(orang: list[dict], daerah: list) -> float:
    """Bagian terbesar titik tubuh satu orang (yang kepalanya terbaca) yang jatuh di dalam `daerah`."""
    paling = 0.0
    for p in orang:
        kp, conf = np.asarray(p["kp"], dtype=np.float64).reshape(17, 2), np.asarray(p["conf"], dtype=np.float64).reshape(17)
        titik = kp[conf >= VISIBLE]
        if len(titik):
            kena = np.zeros(len(titik), dtype=bool)
            for x0, y0, x1, y1 in daerah:
                kena |= (titik[:, 0] >= x0) & (titik[:, 0] <= x1) & (titik[:, 1] >= y0) & (titik[:, 1] <= y1)
            paling = max(paling, float(kena.mean()))
    return paling


def jejak_kepala(rekaman: list) -> dict:
    """nomor orang -> [(waktu, kotak kepala)] dari rekaman [(waktu, JPEG, overlay)]."""
    jejak: dict = {}
    for t, _, overlay in rekaman:
        for n, p in enumerate((overlay or {}).get("orang") or []):
            kotak = _kepala_luar(p)
            if kotak is not None:
                nomor = p.get("id")
                jejak.setdefault(nomor if nomor is not None else ("tanpa_nomor", t, n), []).append((t, kotak))
    return jejak


def _di_tepi(kotak, lebar: int, tinggi: int) -> bool:
    return kotak[0] <= TEPI * lebar or kotak[2] >= (1 - TEPI) * lebar or kotak[3] >= (1 - TEPI) * tinggi


def _bersambung(jejak: dict, nomor, t: float, kotak, sesudah: bool) -> bool:
    """Apakah orang ini hanya berganti nomor: nomor lain mulai (atau berakhir) di tempat dan waktu yang berdekatan."""
    ukuran = max(kotak[2] - kotak[0], kotak[3] - kotak[1])
    for lain, titik in jejak.items():
        if lain == nomor:
            continue
        t2, k2 = titik[0] if sesudah else titik[-1]
        jeda = t2 - t if sesudah else t - t2
        jarak = np.hypot((k2[0] + k2[2] - kotak[0] - kotak[2]) / 2, (k2[1] + k2[3] - kotak[1] - kotak[3]) / 2)
        if 0 < jeda <= SAMBUNG_S and jarak <= 1.5 * max(ukuran, k2[2] - k2[0]):
            return True
    return False


def kepala_tidak_pasti(jejak: dict, t: float, lebar: int, tinggi: int) -> bool:
    """Ada orang yang mestinya masih di gambar pada waktu t tetapi letak kepalanya tidak diketahui (tertutup atau luput dari deteksi)."""
    for nomor, titik in jejak.items():
        if any(abs(x[0] - t) <= SEKITAR_S for x in titik):
            continue
        sebelum = [x for x in titik if x[0] < t]
        sesudah = [x for x in titik if x[0] > t]
        if sebelum and sesudah:
            return True                                       # terlihat sebelum dan sesudahnya: sekarang pasti tertutup
        waktu, kotak = sebelum[-1] if sebelum else sesudah[0]
        if not _di_tepi(kotak, lebar, tinggi) and not _bersambung(jejak, nomor, waktu, kotak, bool(sebelum)):
            return True
    return False


def samarkan_sekitar(rekaman: list, i: int, potong: Callable | None = None, jejak: dict | None = None) -> np.ndarray | None:
    """Gambar ke-i dari rekaman [(waktu, JPEG, overlay)] yang aman dikirim ke luar, atau None bila ada kepala yang tidak pasti tertutup.
    `potong(tinggi, lebar)` -> (y0, y1, x0, x1): hanya bagian itu yang dikembalikan."""
    t, jpeg, overlay = rekaman[i]
    orang = (overlay or {}).get("orang") or []
    terbaca = [p for p in orang if _kotak(p, "kepala") is not None]
    if not terbaca:                                           # tanpa orang terdeteksi, wajah bisa lolos: jangan kirim
        return None
    badan = [_badan_tanpa_kepala(p) for p in orang if _kotak(p, "kepala") is None]
    if None in badan or (badan and _tertutup(terbaca, badan) > TERTUTUP_MAKS):
        return None                                           # letaknya tidak diketahui, atau menutupnya ikut menutup adegannya
    for t2, _, o in rekaman:                                  # terlihat sekejap sebelum/sesudahnya: ikut ditutup selama tidak menutup adegannya
        if t2 != t and abs(t2 - t) <= SEKITAR_S:
            for p in (o or {}).get("orang") or []:
                kotak = _badan_tanpa_kepala(p) if _kotak(p, "kepala") is None else None
                if kotak is not None and _tertutup(terbaca, badan + [kotak]) <= TERTUTUP_MAKS:
                    badan.append(kotak)
    gambar = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    jejak = jejak_kepala(rekaman) if jejak is None else jejak
    if gambar is None or kepala_tidak_pasti(jejak, t, gambar.shape[1], gambar.shape[0]):
        return None
    for titik in jejak.values():
        for t2, kotak in titik:
            if abs(t2 - t) <= SEKITAR_S:
                pikselkan(gambar, kotak)
    for kotak in badan:
        pikselkan(gambar, kotak)
    skala = max(1.0, SISI_WAJAH / max(gambar.shape[:2]))
    if potong is not None:
        y0, y1, x0, x1 = potong(*gambar.shape[:2])
        gambar = gambar[y0:y1, x0:x1]
        if min(gambar.shape[:2]) < 8:
            return None
    for x0, y0, x1, y1 in wajah_tersisa(gambar, skala):
        m = WAJAH_MARGIN * max(x1 - x0, y1 - y0)
        pikselkan(gambar, (x0 - m, y0 - m, x1 + m, y1 + m))
    return gambar

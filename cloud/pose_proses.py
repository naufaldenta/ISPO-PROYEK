"""Model pose di PROSES TERPISAH per kamera, dipasangkan ke kelompok inti miliknya sendiri.

Uji beban di VPS (8 vCPU): satu proses per kamera mencapai total 43-63 penilaian/detik, sedangkan semua model dalam SATU proses hanya 15-21
(thread OpenVINO berbagi satu kolam dalam proses, dan memasang afinitas per thread tidak menolong). Karena itu tiap sesi kamera mendapat
proses pekerjanya sendiri. Objeknya dipakai Engine persis seperti YoloPose (`detect`, `reset`); `tutup()` mengakhiri pekerjanya.
Dinyalakan dengan SAHABAT_CLOUD_POSE_PROSES=1 (docker-compose.yml menyalakannya; tanpa variabel itu mati).
"""
from __future__ import annotations

import multiprocessing as mp
import os
import threading
import time
import weakref

JEDA_PULIH_S = 5.0                  # jeda sesudah gagal memulai ulang pekerja; berlipat sampai 60 dtk
SIAP_MAKS_S = 180.0                 # memuat model + pemanasan di CPU yang sedang sibuk bisa lama


def jumlah_kelompok(n_inti: int, maks_kamera: int, inti_per_kamera: int = 2) -> int:
    """Banyak kelompok inti: tiap kelompok minimal `inti_per_kamera` inti (satu inti saja membuat satu gambar jauh lebih lama), dan tidak lebih
    banyak daripada kamera yang boleh menyala. Kamera yang lebih banyak daripada kelompok berbagi kelompok."""
    return max(1, min(max(1, maks_kamera), n_inti // max(1, inti_per_kamera)))


class PengaturInti:
    """Membagi inti ke kelompok tetap. Pekerja baru mendapat kelompok yang pekerjanya paling sedikit, dan memegangnya sampai selesai."""

    def __init__(self, inti: list[int], jumlah_kelompok: int) -> None:
        from .uji_beban import bagi_inti
        self._kelompok = bagi_inti(sorted(inti), max(1, jumlah_kelompok))
        self._pekerja = [0] * len(self._kelompok)
        self._kunci = threading.Lock()

    def ambil(self) -> tuple[int, list[int]]:
        with self._kunci:
            i = self._pekerja.index(min(self._pekerja))
            self._pekerja[i] += 1
            return i, self._kelompok[i]

    def lepas(self, indeks: int) -> None:
        with self._kunci:
            self._pekerja[indeks] = max(0, self._pekerja[indeks] - 1)

    def ada_yang_lebih_lega(self, indeks: int) -> bool:
        """Pekerja di kelompok ini akan lebih leluasa bila dibuat ulang (kamera lain sudah berhenti dan meninggalkan kelompok kosong)."""
        with self._kunci:
            return self._pekerja[indeks] - 1 > min(self._pekerja)


def pengatur_dari_env(inti: list[int], env=None) -> PengaturInti:
    """Pembagian inti yang dipakai server; alat uji beban memakai yang sama supaya angkanya mewakili server."""
    env = os.environ if env is None else env

    def angka(nama: str, bawaan: int) -> int:
        try:
            return max(1, int(env.get(nama) or bawaan))
        except ValueError:
            return bawaan
    return PengaturInti(inti, jumlah_kelompok(len(inti), angka("SAHABAT_CLOUD_MAKS_KAMERA", 6), angka("SAHABAT_CLOUD_INTI_PER_KAMERA", 2)))


def _pekerja(conn, imgsz: int, inti: list[int] | None, buat) -> None:
    try:
        if inti and hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, set(inti))
        if inti:                                              # NumPy/PyTorch di pekerja mengikuti kelompoknya, bukan seluruh kuota server
            for nama in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                os.environ[nama] = str(len(inti))
        if buat is None:
            from sahabat.pose import YoloPose
            buat = YoloPose
        pose = buat(imgsz)
        conn.send(("siap", None))
    except BaseException as exc:                              # noqa: BLE001 - induk harus tahu gagalnya
        conn.send(("err", f"{exc.__class__.__name__}: {exc}"))
        return
    while True:
        try:
            pesan = conn.recv()
        except EOFError:
            return                                            # induk sudah tidak ada
        if pesan is None:
            return
        perintah, isi = pesan
        try:
            if perintah == "detect":
                conn.send(("ok", pose.detect(isi)))
            elif perintah == "reset":
                if hasattr(pose, "reset"):
                    pose.reset()
                conn.send(("ok", None))
        except BaseException as exc:                          # noqa: BLE001
            conn.send(("err", f"{exc.__class__.__name__}: {exc}"))


class _Pengelola:
    """Memegang satu proses pekerja dan menghidupkannya lagi bila mati (mis. dihentikan sistem karena memori). Sengaja tidak mengenal PoseProses,
    supaya PoseProses yang dibuang tetap bisa dibersihkan walau utas pemulih sedang berjalan."""

    def __init__(self, imgsz: int, pengatur: PengaturInti | None, buat) -> None:
        self.imgsz, self.pengatur, self.buat = imgsz, pengatur, buat
        self.indeks, self.inti = pengatur.ambil() if pengatur is not None else (-1, None)
        self.proses = self.conn = None
        self.kunci = threading.Lock()                         # pipa dan pekerja yang sedang dipakai
        self._selesai = threading.Event()
        self._memulihkan = False
        self._coba_lagi = 0.0
        self._jeda = JEDA_PULIH_S

    def mulai(self):
        """(proses, pipa) pekerja baru yang sudah siap menilai."""
        ctx = mp.get_context("spawn")                         # fork dari proses berutas banyak (OpenVINO, server) tidak aman
        conn, anak = ctx.Pipe()
        proses = ctx.Process(target=_pekerja, args=(anak, self.imgsz, self.inti, self.buat), daemon=True)
        proses.start()
        anak.close()
        try:
            if not conn.poll(SIAP_MAKS_S):
                raise TimeoutError("Pekerja pose tidak siap tepat waktu.")
            status, isi = conn.recv()
            if status != "siap":
                raise RuntimeError(f"Pekerja pose gagal dimulai: {isi}")
        except BaseException:
            _hentikan(proses, conn)
            raise
        return proses, conn

    def pulihkan(self) -> None:
        """Pekerja mati: bersihkan, lalu buat yang baru di latar. Percobaan yang gagal dijarangkan. Dipanggil dengan `kunci` dipegang."""
        if self._memulihkan or self._selesai.is_set() or time.monotonic() < self._coba_lagi:
            return
        self._memulihkan = True
        lama, self.proses, self.conn = (self.proses, self.conn), None, None
        print("[pose] proses pekerja berhenti sendiri; dimulai ulang di latar", flush=True)
        threading.Thread(target=self._kerja_pulih, args=lama, name="pulihkan-pose", daemon=True).start()

    def _kerja_pulih(self, proses, conn) -> None:
        if proses is not None:
            _hentikan(proses, conn)
        baru = None
        try:
            baru = self.mulai()
        except Exception as exc:                              # noqa: BLE001 - dicoba lagi pada penilaian berikutnya
            print(f"[pose] pekerja belum bisa dimulai ulang: {exc.__class__.__name__}: {exc}", flush=True)
        with self.kunci:
            self._memulihkan = False
            if baru is None:
                self._coba_lagi, self._jeda = time.monotonic() + self._jeda, min(self._jeda * 2, 60.0)
            elif not self._selesai.is_set():
                self.proses, self.conn = baru
                self._jeda, baru = JEDA_PULIH_S, None
                print("[pose] pekerja menilai lagi", flush=True)
        if baru is not None:                                  # kameranya sudah ditutup selama pemulihan
            _hentikan(*baru)

    def akhiri(self) -> None:
        if self._selesai.is_set():
            return
        self._selesai.set()
        # Tunggu penilaian yang sedang berjalan: dua utas tidak boleh menulis ke pipa yang sama. Yang macet tetap dihentikan.
        dapat = self.kunci.acquire(timeout=5)
        try:
            if self.proses is not None:
                _hentikan(self.proses, self.conn)
        finally:
            if dapat:
                self.kunci.release()
        if self.pengatur is not None:
            self.pengatur.lepas(self.indeks)


def _hentikan(proses, conn) -> None:
    try:
        conn.send(None)
    except (OSError, ValueError):
        pass
    proses.join(timeout=3)
    if proses.is_alive():
        proses.terminate()
        proses.join(timeout=3)
    try:
        conn.close()
    except OSError:
        pass


class PoseProses:
    def __init__(self, imgsz: int, pengatur: PengaturInti | None = None, buat=None) -> None:
        self._p = _Pengelola(imgsz, pengatur, buat)
        self._akhir = weakref.finalize(self, self._p.akhiri)  # sesi selesai dan mesin dibuang: pekerja ikut berhenti
        try:
            self._p.proses, self._p.conn = self._p.mulai()
        except BaseException:
            self.tutup()
            raise

    @property
    def _proses(self):
        return self._p.proses

    def _panggil(self, perintah: str, isi=None):
        p = self._p
        with p.kunci:
            if p.conn is None:
                p.pulihkan()
                raise RuntimeError("Pekerja pose sedang dimulai ulang.")
            try:
                p.conn.send((perintah, isi))
                status, hasil = p.conn.recv()
            except (EOFError, OSError) as exc:                # proses pekerja mati; sampai siap lagi kamera ditandai tidak dapat dinilai
                p.pulihkan()
                raise RuntimeError("Pekerja pose berhenti mendadak.") from exc
        if status != "ok":
            raise RuntimeError(f"Pekerja pose: {hasil}")
        return hasil

    def detect(self, frame):
        return self._panggil("detect", frame)

    def reset(self) -> None:
        self._panggil("reset")

    def kurang_tepat(self) -> bool:
        """Ada kelompok inti yang lebih lega daripada milik pekerja ini."""
        return self._p.pengatur is not None and self._akhir.alive and self._p.pengatur.ada_yang_lebih_lega(self._p.indeks)

    def tutup(self) -> None:
        self._akhir()

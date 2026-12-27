"""PoseProses: model pose di proses terpisah per kamera (bukti dari uji beban VPS: satu proses banyak model jauh lebih lambat)."""
import multiprocessing as mp
import threading
import gc
import os
import time

import numpy as np
import pytest

from cloud.pose_proses import PengaturInti, PoseProses, jumlah_kelompok, pengatur_dari_env
from sahabat.types import Person


class PoseTiruan:
    def __init__(self, imgsz):
        self.imgsz, self.dipanggil = imgsz, 0

    def detect(self, frame):
        self.dipanggil += 1
        if frame.shape[0] == 1:
            raise ValueError("frame rusak")
        xy = np.full((17, 2), float(frame.shape[1]), dtype=np.float32)
        return [Person(self.dipanggil, xy, np.ones(17, dtype=np.float32), (0.0, 0.0, 1.0, 1.0))]

    def reset(self):
        self.dipanggil = 0


def buat_tiruan(imgsz):
    return PoseTiruan(imgsz)


def buat_gagal(imgsz):
    raise FileNotFoundError("model tidak ada")


def test_pekerja_menjawab_detect_dan_reset_lintas_proses():
    pose = PoseProses(416, buat=buat_tiruan)
    try:
        a = pose.detect(np.zeros((4, 7, 3), np.uint8))
        assert a[0].track_id == 1 and a[0].kp.shape == (17, 2) and a[0].kp[0, 0] == 7.0           # Person utuh melewati pipa
        assert pose.detect(np.zeros((4, 7, 3), np.uint8))[0].track_id == 2
        pose.reset()
        assert pose.detect(np.zeros((4, 7, 3), np.uint8))[0].track_id == 1                        # keadaan pekerja dikosongkan
        assert pose._proses.pid != os.getpid()
    finally:
        pose.tutup()


def test_galat_di_pekerja_sampai_ke_pemanggil_dan_pekerja_tetap_hidup():
    pose = PoseProses(416, buat=buat_tiruan)
    try:
        with pytest.raises(RuntimeError, match="frame rusak"):
            pose.detect(np.zeros((1, 7, 3), np.uint8))
        assert pose.detect(np.zeros((4, 7, 3), np.uint8))[0].track_id >= 1
    finally:
        pose.tutup()


def test_gagal_memuat_model_dilaporkan_dan_kelompok_inti_dilepas():
    pengatur = PengaturInti([0, 1], 2)
    with pytest.raises(RuntimeError, match="model tidak ada"):
        PoseProses(416, pengatur, buat=buat_gagal)
    assert pengatur.ambil()[0] == 0 and pengatur.ambil()[0] == 1                            # kedua kelompok bebas lagi


def test_tutup_menghentikan_proses_dan_melepas_kelompok():
    pengatur = PengaturInti([0, 1, 2, 3], 2)
    pose = PoseProses(416, pengatur, buat=buat_tiruan)
    proses = pose._proses
    assert proses.is_alive() and pengatur._pekerja == [1, 0]
    pose.tutup()
    assert not proses.is_alive() and pengatur._pekerja == [0, 0]
    pose.tutup()                                                                            # aman dipanggil dua kali


def test_objek_dibuang_tanpa_tutup_pekerjanya_tetap_dihentikan():
    pose = PoseProses(416, buat=buat_tiruan)
    proses = pose._proses
    del pose
    gc.collect()
    for _ in range(50):
        if not proses.is_alive():
            break
        time.sleep(0.1)
    assert not proses.is_alive()


def test_pengatur_inti_membagi_rata_lalu_berbagi_yang_paling_lega():
    p = PengaturInti([0, 1, 2, 3, 4, 5], 3)
    a, b, c = p.ambil(), p.ambil(), p.ambil()
    assert [x[0] for x in (a, b, c)] == [0, 1, 2]
    assert sorted(a[1] + b[1] + c[1]) == [0, 1, 2, 3, 4, 5] and not set(a[1]) & set(b[1])
    assert p.ambil()[0] == 0                                                                # semua terisi: berbagi, mulai dari kelompok pertama
    p.lepas(1)
    assert p.ambil()[0] == 1                                                                # yang kosong didahulukan


@pytest.mark.parametrize("inti, maks, per, harapan", [(7, 6, 2, 3), (8, 6, 2, 4), (8, 2, 2, 2), (8, 1, 2, 1), (8, 16, 1, 8), (1, 6, 2, 1), (2, 6, 4, 1)])
def test_jumlah_kelompok_menjaga_inti_minimal_tiap_kamera(inti, maks, per, harapan):
    assert jumlah_kelompok(inti, maks, per) == harapan


def test_batas_kamera_yang_besar_tidak_lagi_membuat_tiap_kamera_hanya_satu_inti():
    p = pengatur_dari_env(list(range(8)), {"SAHABAT_CLOUD_MAKS_KAMERA": "16"})
    assert [len(p.ambil()[1]) for _ in range(4)] == [2, 2, 2, 2]
    assert len(pengatur_dari_env(list(range(8)), {"SAHABAT_CLOUD_MAKS_KAMERA": "abc", "SAHABAT_CLOUD_INTI_PER_KAMERA": ""}).ambil()[1]) == 2


def test_cadangan_dibuat_ulang_bila_kamera_lain_meninggalkan_kelompok_kosong():
    from cloud.pemroses import CadanganPose
    p, dibuat = PengaturInti([0, 1, 2, 3], 2), []

    class Pose:
        def __init__(self):
            self.i, self.ditutup = p.ambil()[0], False
            dibuat.append(self)

        def kurang_tepat(self):
            return p.ada_yang_lebih_lega(self.i)

        def tutup(self):
            self.ditutup = True
            p.lepas(self.i)

    kamera1, kamera2 = p.ambil()[0], p.ambil()[0]
    cadangan = CadanganPose(Pose)
    cadangan.isi()
    assert cadangan.tunggu_siap(5) and dibuat[0].i == kamera1                                # berbagi kelompok dengan kamera 1
    cadangan.segarkan()
    assert len(dibuat) == 1                                                                 # belum ada yang lebih lega: tidak dibuat ulang
    p.lepas(kamera2)
    cadangan.segarkan()
    assert cadangan.tunggu_siap(5) and dibuat[0].ditutup and dibuat[1].i == kamera2


def buat_lapor_thread(imgsz):
    import os

    class P:
        def detect(self, frame):
            return [os.environ["OMP_NUM_THREADS"], os.environ["OPENBLAS_NUM_THREADS"]]
    return P()


def test_pekerja_membatasi_thread_sebanyak_kelompok_intinya():
    pose = PoseProses(416, PengaturInti([0, 1, 2, 3], 2), buat=buat_lapor_thread)
    try:
        assert pose.detect(np.zeros((4, 7, 3), np.uint8)) == ["2", "2"]
    finally:
        pose.tutup()


def test_pekerja_yang_mati_dihidupkan_lagi_dan_kamera_menilai_lagi():
    pengatur = PengaturInti([0, 1, 2, 3], 2)
    pose = PoseProses(416, pengatur, buat=buat_tiruan)
    gambar = np.zeros((4, 7, 3), np.uint8)
    try:
        lama = pose._proses
        lama.terminate()
        lama.join(5)
        with pytest.raises(RuntimeError, match="berhenti mendadak"):
            pose.detect(gambar)
        for _ in range(150):
            try:
                hasil = pose.detect(gambar)
                break
            except RuntimeError as exc:
                assert "dimulai ulang" in str(exc)
                time.sleep(0.1)
        assert hasil[0].track_id >= 1 and pose._proses.pid != lama.pid
        assert pengatur._pekerja == [1, 0]                                                  # kelompok intinya tetap, tidak dihitung dua kali
    finally:
        pose.tutup()
    assert pengatur._pekerja == [0, 0]


def test_ditutup_saat_pemulihan_tidak_meninggalkan_proses():
    pose = PoseProses(416, buat=buat_tiruan)
    pose._proses.terminate()
    pose._proses.join(5)
    with pytest.raises(RuntimeError):
        pose.detect(np.zeros((4, 7, 3), np.uint8))
    pose.tutup()
    for _ in range(100):
        if not any(t.name == "pulihkan-pose" for t in threading.enumerate()):
            break
        time.sleep(0.1)
    assert pose._proses is None and not mp.active_children()

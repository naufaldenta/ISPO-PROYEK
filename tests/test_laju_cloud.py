"""Laju penilaian cloud: bisa diatur (SAHABAT_CLOUD_FPS), lama konfirmasi alarm tetap pada laju berapa pun, dan jumlah thread inferensi
mengikuti kuota CPU kontainer (kuota Docker tidak membatasi jumlah inti yang dilihat OpenVINO)."""
import math
import os

import numpy as np
import pytest

from cloud import cpu
from cloud.sesi_kamera import MIN_ANTAR_S, PembatasLaju, config_laju, fps_cloud
from sahabat.config import Config


@pytest.mark.parametrize("env, harapan", [({}, 10.0), ({"SAHABAT_CLOUD_FPS": "20"}, 20.0), ({"SAHABAT_CLOUD_FPS": "10"}, 10.0),
                                          ({"SAHABAT_CLOUD_FPS": "2"}, 5.0), ({"SAHABAT_CLOUD_FPS": "999"}, 30.0),
                                          ({"SAHABAT_CLOUD_FPS": "abc"}, 10.0), ({"SAHABAT_CLOUD_FPS": ""}, 10.0)])
def test_laju_dari_env_dibatasi_dan_kembali_ke_bawaan_bila_salah(env, harapan):
    assert fps_cloud(env) == harapan


def test_frame_yang_lebih_rapat_dari_laju_dilewati():
    assert MIN_ANTAR_S == pytest.approx(0.5 / fps_cloud(os.environ))


def test_konfirmasi_alarm_dihitung_dalam_detik_pada_semua_laju():
    dasar = Config()
    assert not dasar.konfirmasi_detik                                             # aplikasi lokal tidak berubah
    for fps in (5.0, 10.0, 15.0):
        c = config_laju(dasar, fps)
        assert c.rate_hz == fps and c.konfirmasi_detik
        assert (c.confirm_k, c.confirm_n, c.fall_confirm_k, c.fall_confirm_n) == (6, 10, 3, 5)
        assert c.history_s == dasar.history_s and c.fall_window_s == dasar.fall_window_s


def test_kuota_cpu_cgroup_v2_dan_v1():
    assert cpu.kuota_cgroup(lambda p: "600000 100000\n" if p.endswith("cpu.max") else None) == 6.0
    assert cpu.kuota_cgroup(lambda p: "max 100000\n" if p.endswith("cpu.max") else None) is None
    assert cpu.kuota_cgroup(lambda p: {"cpu.cfs_quota_us": "250000\n", "cpu.cfs_period_us": "100000\n"}.get(p.rsplit("/", 1)[-1])) == 2.5
    assert cpu.kuota_cgroup(lambda p: {"cpu.cfs_quota_us": "-1\n", "cpu.cfs_period_us": "100000\n"}.get(p.rsplit("/", 1)[-1])) is None
    assert cpu.kuota_cgroup(lambda p: None) is None


def test_jumlah_thread_mengikuti_kuota_inti_tersedia_dan_env():
    v2 = lambda p: "600000 100000" if p.endswith("cpu.max") else None            # noqa: E731
    assert cpu.thread_efektif({}, inti_tersedia=16, baca=v2) == 6
    assert cpu.thread_efektif({}, inti_tersedia=4, baca=v2) == 4                  # tak boleh melebihi inti nyata
    assert cpu.thread_efektif({}, inti_tersedia=8, baca=lambda p: None) == 8      # tanpa kuota: tidak mengubah apa pun
    assert cpu.thread_efektif({"SAHABAT_CLOUD_CPU": "3"}, inti_tersedia=16, baca=lambda p: None) == 3
    assert cpu.thread_efektif({"SAHABAT_CLOUD_CPU": "0"}, inti_tersedia=16, baca=lambda p: None) == 16     # salah: diabaikan
    assert cpu.thread_efektif({}, inti_tersedia=16, baca=lambda p: "250000 100000" if p.endswith("cpu.max") else None) == math.ceil(2.5)


def test_batasi_hanya_mengecilkan_afinitas_dan_mengisi_env(monkeypatch):
    dipasang = {}
    monkeypatch.setattr(cpu.os, "sched_getaffinity", lambda _: set(range(16)), raising=False)
    monkeypatch.setattr(cpu.os, "sched_setaffinity", lambda pid, inti: dipasang.update(inti=set(inti)), raising=False)
    v2 = lambda p: "600000 100000" if p.endswith("cpu.max") else None            # noqa: E731
    env = {}
    n = cpu.batasi(env, baca=v2)
    assert n == 6 and len(dipasang["inti"]) == 6 and dipasang["inti"] <= set(range(16))
    assert env["OMP_NUM_THREADS"] == "6" and env["OPENBLAS_NUM_THREADS"] == "6"
    env2 = {"OMP_NUM_THREADS": "2"}
    cpu.batasi(env2, baca=v2)
    assert env2["OMP_NUM_THREADS"] == "2"                                         # pilihan admin yang sudah ada tidak ditimpa
    dipasang.clear()
    assert cpu.batasi({}, baca=lambda p: None) == 16 and "inti" not in dipasang    # tanpa kuota: tidak menyentuh afinitas


def _dinilai(waktu, fps=10.0):
    p = PembatasLaju(fps)
    return [t for t in waktu if p.boleh(t)]


def test_kamera_10_per_detik_yang_datangnya_tidak_rata_tetap_dinilai_semua():
    acak = np.random.default_rng(0)
    waktu = [i * 0.1 + float(g) for i, g in enumerate(acak.uniform(-0.02, 0.02, 600))]                  # jarak 0,06 sampai 0,14 detik
    assert len(_dinilai(waktu)) >= 0.97 * len(waktu)


@pytest.mark.parametrize("kirim", [12, 15, 30, 200])
def test_kiriman_yang_lebih_cepat_dinilai_10_per_detik_bukan_separuhnya(kirim):
    dinilai = _dinilai([i / kirim for i in range(kirim * 20)])
    assert 9.3 * 20 <= len(dinilai) <= 10 * 20 + 1
    assert min(b - a for a, b in zip(dinilai, dinilai[1:])) >= 0.05 - 1e-9


def test_jeda_panjang_tidak_menabung_jatah():
    assert _dinilai([0.0, 60.0, 60.01, 60.02, 60.03]) == [0.0, 60.0]

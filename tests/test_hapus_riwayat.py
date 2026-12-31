"""Hapus riwayat permanen oleh superadmin: semua tempat satu kejadian disimpan ikut bersih, dan yang di luar rentang tidak tersentuh."""
import gzip
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from cloud.app import create_app
from cloud.data_latih import DataLatih
from cloud.pemroses import RegistriRiwayat
from cloud.store import Toko
from sahabat.riwayat import Riwayat

SANDI = "sandi-panjang-123"
T0 = 1_790_000_000.0
JPEG = b"\xff\xd8\xff\xe0tiruan"


class Jam:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


def catat(r, toko, latih, sid, jam, t):
    """Satu kejadian lengkap seperti di server: catatan, klip, suara, baris basis data, dan penilaian AI beserta bahan latihnya."""
    jam.t = t
    r.frame(1.0, JPEG)
    k = r.event(1.0, "kekerasan", "full", [1], kamera_nama="Kamera browser")
    r.frame(9.0, JPEG)
    (r.folder / "suara").mkdir(exist_ok=True)
    for akhiran in ("wav", "json"):
        (r.folder / "suara" / f"{k.id}.{akhiran}").write_bytes(b"x")
    toko.simpan_kejadian(toko.perangkat_browser(sid), {"id": k.id, "waktu": k.waktu, "jenis": "kekerasan", "kamera_nama": "Kamera browser"})
    latih.catat(sid, {"ai": "kekerasan", "kita": "kekerasan", "pemicu": "alarm_kita", "pose": [[1, 2]]})
    return k.id


@pytest.fixture()
def dunia(tmp_path):
    jam = Jam(T0)
    t = Toko(tmp_path / "cloud.db", clock=jam)
    t.daftar_sekolah("Pusat", "super@x.id", SANDI)
    t.jadikan_superadmin("super@x.id")
    t.daftar_sekolah("SMP 1", "admin1@x.id", SANDI)
    latih = DataLatih(t, tmp_path / "latih_ai", waktu=jam)
    app = create_app(t, kode_daftar="kode")
    app.state.registri = RegistriRiwayat(tmp_path, t, buat=lambda f, s: Riwayat(f, keep_days=3650, clock=jam, background=False,
                                                                                free_bytes=lambda p: 1 << 40))
    app.state.ai_cloud = SimpleNamespace(data_latih=latih, router=SimpleNamespace(status=lambda: []))
    c = TestClient(app)

    def masuk(email):
        return {"authorization": "Bearer " + c.post("/api/masuk", json={"email": email, "sandi": SANDI}).json()["token"]}
    ids = {}
    for sid in (1, 2):
        r = app.state.registri.ambil(sid)
        ids[sid] = [catat(r, t, latih, sid, jam, T0 + d) for d in (0, 3600, 7200)]
        app.state.registri.lepas(sid)
    jam.t = T0 + 9000
    return SimpleNamespace(c=c, t=t, app=app, jam=jam, ids=ids, dir=tmp_path, s=masuk("super@x.id"), a=masuk("admin1@x.id"))


def isi(d, sid):
    """Nomor kejadian yang masih ada di tiap tempat."""
    f = d.dir / "klip" / str(sid)
    latih = []
    for p in sorted((d.dir / "latih_ai" / str(sid)).glob("*.gz")):
        latih += [json.loads(b)["waktu"] - T0 for b in gzip.open(p, "rt", encoding="utf-8")]
    return {"catatan": [json.loads(b)["id"] for b in (f / "riwayat.jsonl").read_text(encoding="utf-8").splitlines()],
            "klip": sorted(p.stem for p in (f / "klip").glob("*")), "suara": sorted({p.stem for p in (f / "suara").glob("*")}),
            "basis": [r[0] for r in d.t._db.execute("SELECT id_lokal FROM kejadian WHERE sekolah_id = ? ORDER BY waktu", (sid,))],
            "ai": [r[0] - T0 for r in d.t._db.execute("SELECT waktu FROM penilaian_ai WHERE sekolah_id = ? ORDER BY waktu", (sid,))],
            "latih": latih}


def utuh(ids, waktu):
    return {"catatan": ids, "klip": ids, "suara": ids, "basis": ids, "ai": waktu, "latih": waktu}


def test_rentang_terhapus_di_semua_tempat_dan_yang_lain_tidak_tersentuh(dunia):
    d = dunia
    r = d.c.get("/api/super/riwayat", params={"akun": 2, "dari": T0 + 3000, "sampai": T0 + 4000}, headers=d.s).json()
    assert (r["kejadian"], r["klip"], r["suara"], r["penilaian"]) == (1, 1, 1, 1) and [x["id"] for x in r["daftar"]] == [d.ids[2][1]]
    assert isi(d, 2) == utuh(d.ids[2], [0, 3600, 7200])                    # melihat tidak menghapus
    h = d.c.post("/api/super/riwayat/hapus", json={"akun": 2, "dari": T0 + 3000, "sampai": T0 + 4000, "konfirmasi": "SMP 1"}, headers=d.s)
    assert h.status_code == 200 and h.json()["dihapus"]["kejadian"] == 1
    assert isi(d, 2) == utuh([d.ids[2][0], d.ids[2][2]], [0, 7200])
    assert isi(d, 1) == utuh(d.ids[1], [0, 3600, 7200])                    # akun lain
    log = d.c.get("/api/super/log", params={"aksi": "riwayat_hapus"}, headers=d.s).json()
    assert len(log["baris"]) == 1


def test_tanpa_rentang_menghapus_seluruh_riwayat_akun(dunia):
    d = dunia
    assert d.c.post("/api/super/riwayat/hapus", json={"akun": 2, "konfirmasi": "SMP 1"}, headers=d.s).json()["ok"]
    assert isi(d, 2) == utuh([], []) and isi(d, 1) == utuh(d.ids[1], [0, 3600, 7200])
    assert not list((d.dir / "latih_ai" / "2").glob("*"))                  # berkas harian kosong tidak ditinggal
    assert b"Kamera browser" in (d.dir / "cloud.db").read_bytes()          # milik akun 1 masih ada


def test_hanya_superadmin_dan_nama_akun_wajib_diketik_persis(dunia):
    d = dunia
    badan = {"akun": 2, "konfirmasi": "SMP 1"}
    assert d.c.get("/api/super/riwayat", params={"akun": 2}).status_code == 401
    assert d.c.get("/api/super/riwayat", params={"akun": 2}, headers=d.a).status_code == 403
    assert d.c.post("/api/super/riwayat/hapus", json=badan, headers=d.a).status_code == 403
    for salah in ({"akun": 2}, {"akun": 2, "konfirmasi": "smp 1"}, {**badan, "dari": "kemarin"}, {**badan, "dari": T0 + 10, "sampai": T0},
                  {**badan, "dari": True}):
        assert d.c.post("/api/super/riwayat/hapus", json=salah, headers=d.s).status_code == 400, salah
    assert d.c.post("/api/super/riwayat/hapus", json={"akun": 99, "konfirmasi": ""}, headers=d.s).status_code == 404
    assert isi(d, 2) == utuh(d.ids[2], [0, 3600, 7200])


def test_ditolak_selama_kamera_akun_itu_menyala_bila_rentangnya_sampai_sekarang(dunia, monkeypatch):
    d = dunia
    d.app.state.hub = SimpleNamespace(snapshot=lambda sid: [1] if sid == 2 else [])
    h = d.c.post("/api/super/riwayat/hapus", json={"akun": 2, "konfirmasi": "SMP 1"}, headers=d.s)
    assert h.status_code == 409 and "kamera" in h.json()["error"].lower()
    assert isi(d, 2) == utuh(d.ids[2], [0, 3600, 7200])
    lama = {"akun": 2, "konfirmasi": "SMP 1", "sampai": T0 + 4000}         # kejadian lama tetap bisa dihapus tanpa mematikan kamera
    assert d.c.post("/api/super/riwayat/hapus", json=lama, headers=d.s).status_code == 200
    assert isi(d, 2)["catatan"] == [d.ids[2][2]]


def test_klip_yang_masih_dikumpulkan_tidak_muncul_lagi_sesudah_dihapus(tmp_path):
    jam = Jam(T0)
    r = Riwayat(tmp_path, clock=jam, background=False, free_bytes=lambda p: 1 << 40)
    r.frame(1.0, JPEG)
    r.event(1.0, "jatuh", "full", [1])
    assert r.hapus_rentang(T0 - 1, T0 + 1)["kejadian"] == 1
    r.frame(9.0, JPEG)
    r.close()
    assert not list((tmp_path / "klip").glob("*")) and r.list() == []


def test_berkas_yang_gagal_dihapus_dilaporkan_dan_bisa_diulang(dunia, monkeypatch):
    from pathlib import Path
    d, asli = dunia, Path.unlink

    def gagal(self, *a, **k):
        if self.suffix == ".zip":
            raise PermissionError("terkunci")
        return asli(self, *a, **k)
    monkeypatch.setattr(Path, "unlink", gagal)
    badan = {"akun": 2, "konfirmasi": "SMP 1"}
    h = d.c.post("/api/super/riwayat/hapus", json=badan, headers=d.s)
    assert h.status_code == 500 and not h.json()["ok"]
    assert isi(d, 2)["catatan"] == d.ids[2]                                # catatan tetap ada supaya bisa diulang, bukan hilang diam-diam
    monkeypatch.setattr(Path, "unlink", asli)
    assert d.c.post("/api/super/riwayat/hapus", json=badan, headers=d.s).json()["ok"]
    assert isi(d, 2) == utuh([], [])

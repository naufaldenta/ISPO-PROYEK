"""Hapus riwayat permanen (hanya superadmin): semua jejak kejadian satu akun pada satu rentang waktu.

Satu kejadian tersimpan di beberapa tempat; semuanya dibersihkan bersama:
- catatan (riwayat.jsonl), klip gambar, dan rekaman suara di folder klip akun itu (sahabat/riwayat.py);
- baris tabel kejadian dan penilaian_ai di basis data;
- bahan latih kerangka tubuh dan teks ucapan dari momen itu (cloud/data_latih.py).

Yang TIDAK ikut: log aktivitas (siapa masuk dan siapa menghapus), cadangan basis data yang sudah disalin ke luar volume data, model yang
sudah terlanjur dilatih, pesan WhatsApp yang sudah terkirim, dan salinan sementara di mitra pemeriksa.

Berkas dihapus lebih dulu, baris basis data terakhir: bila ada berkas yang gagal dihapus, permintaan gagal dan bisa diulang.
"""
from __future__ import annotations

from .data_latih import DataLatih
from .store import CloudError

SELAMANYA = 4_102_444_800.0                    # tahun 2100: batas waktu kejadian yang diterima Toko
MAKS_DAFTAR = 200


def rentang(dari, sampai) -> tuple[float, float]:
    """(dari, sampai) dalam detik epoch; None = tanpa batas di sisi itu."""
    hasil = []
    for nilai, bawaan in ((dari, 0.0), (sampai, SELAMANYA)):
        if nilai is None:
            nilai = bawaan
        if isinstance(nilai, bool) or not isinstance(nilai, (int, float)) or not 0 <= nilai <= SELAMANYA:
            raise CloudError("Rentang waktu tidak valid.")
        hasil.append(float(nilai))
    if hasil[0] > hasil[1]:
        raise CloudError("Waktu mulai harus sebelum waktu selesai.")
    return hasil[0], hasil[1]


class HapusRiwayat:
    def __init__(self, toko, registri, data_latih: DataLatih | None = None) -> None:
        self.toko, self.registri = toko, registri
        self.latih = data_latih or DataLatih(toko, registri.data_dir / "latih_ai")

    def _pakai(self, sekolah_id: int, fn):
        riwayat = self.registri.ambil(sekolah_id)
        try:
            return fn(riwayat)
        finally:
            self.registri.lepas(sekolah_id)

    def lihat(self, sekolah_id: int, dari: float, sampai: float) -> dict:
        """Yang akan terhapus: jumlah di tiap tempat dan daftar kejadian terbaru (waktu, jenis, kamera), tanpa gambar atau suara."""
        catatan = self._pakai(sekolah_id, lambda r: r.dalam_rentang(dari, sampai))
        with self.toko._lock:
            basis = {x["id_lokal"] for x in self.toko._db.execute(
                "SELECT id_lokal FROM kejadian WHERE sekolah_id = ? AND waktu BETWEEN ? AND ?", (sekolah_id, dari, sampai))}
            ai = self.toko._db.execute("SELECT count(*) FROM penilaian_ai WHERE sekolah_id = ? AND waktu BETWEEN ? AND ?",
                                       (sekolah_id, dari, sampai)).fetchone()[0]
        return {"kejadian": len(basis | {x["id"] for x in catatan}), "klip": sum(x["klip"] for x in catatan),
                "suara": sum(x["suara"] for x in catatan), "penilaian": ai, "daftar": catatan[::-1][:MAKS_DAFTAR]}

    def hapus(self, sekolah_id: int, dari: float, sampai: float) -> dict:
        """Menghapus permanen. OSError bila ada berkas yang tidak bisa dihapus (catatannya tetap ada, jadi bisa diulang)."""
        berkas = self._pakai(sekolah_id, lambda r: r.hapus_rentang(dari, sampai))
        self.latih.hapus(sekolah_id, dari, sampai)
        db, ids = self.toko._db, berkas.pop("id")
        with self.toko._lock:
            db.execute("PRAGMA secure_delete = ON")                        # isi baris ditimpa nol, bukan hanya ditandai kosong
            db.execute("BEGIN")
            try:
                n = db.execute("DELETE FROM kejadian WHERE sekolah_id = ? AND waktu BETWEEN ? AND ?", (sekolah_id, dari, sampai)).rowcount
                for i in ids:
                    n += db.execute("DELETE FROM kejadian WHERE sekolah_id = ? AND id_lokal = ?", (sekolah_id, i)).rowcount
                ai = db.execute("DELETE FROM penilaian_ai WHERE sekolah_id = ? AND waktu BETWEEN ? AND ?",
                                (sekolah_id, dari, sampai)).rowcount
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
        return {**berkas, "kejadian": max(n, berkas["kejadian"]), "penilaian": ai}

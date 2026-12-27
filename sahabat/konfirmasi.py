"""Konfirmasi alarm "k dari n penilaian", dihitung sebagai lamanya dalam detik.

Aturan jatuh (3 dari 5) dan kekerasan (6 dari 10) disetel pada 10 penilaian per detik. Bila komputer hanya sanggup 3 sampai 5 per detik,
menghitung JUMLAH penilaian membuat alarm terlambat atau tidak pernah menyala. Di sini tiap penilaian bernilai selang waktu sejak penilaian
sebelumnya, jadi syaratnya tetap "0,6 detik dari 1 detik terakhir" pada laju berapa pun. Pada 10 per detik hasilnya sama dengan k dari n.
"""
from __future__ import annotations

from collections import deque

LAJU_ACUAN = 10.0           # penilaian per detik saat k dan n disetel
SELANG_MAKS_S = 0.4         # satu penilaian tidak pernah mewakili lebih lama dari ini (kamera sempat tersendat)
SUARA_MIN = 2               # satu penilaian saja tidak pernah cukup, selambat apa pun lajunya
_LONGGAR = 0.3              # dalam satuan penilaian: jeda antar frame tidak pernah tepat 0,1 detik
_EPS = 0.01


class SuaraKonfirmasi:
    """Hasil penilaian terakhir satu orang atau satu pasangan. detik=False: k dari n penilaian terakhir, seperti semula."""

    def __init__(self, k: int, n: int, detik: bool) -> None:
        self.k, self.n, self.detik = k, n, detik
        self._suara: deque[tuple[float, float, bool]] = deque(maxlen=None if detik else n)

    def tambah(self, t: float, selang: float, tinggi: bool) -> None:
        self._suara.append((t, min(max(selang, 0.0), SELANG_MAKS_S), bool(tinggi)))
        if self.detik:                                      # pada laju sangat rendah jendelanya tetap memuat dua penilaian
            jendela = max(self.n / LAJU_ACUAN, 2.1 * min(selang, 1.0))
            while t - self._suara[0][0] >= jendela - _EPS:
                self._suara.popleft()

    @property
    def terakhir(self) -> bool:
        return bool(self._suara) and self._suara[-1][2]

    def kosongkan(self) -> None:
        self._suara.clear()

    def cukup(self) -> bool:
        tinggi = [s for _, s, v in self._suara if v]
        if not self.detik:
            return len(tinggi) >= self.k
        return len(tinggi) >= min(SUARA_MIN, self.k) and sum(tinggi) >= (self.k - _LONGGAR) / LAJU_ACUAN

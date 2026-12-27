"""Isyarat murah (lokal, tanpa AI) bahwa satu ucapan mungkin ejekan, ancaman, atau pengucilan tanpa kata kasar.

Isyarat TIDAK pernah membunyikan peringatan. Gunanya hanya menentukan KAPAN pemeriksa membaca teks: ucapan berisyarat dinilai saat itu juga,
yang lain menunggu putaran 15 detik seperti biasa. Karena itu daftarnya sengaja longgar: salah isyarat hanya berarti satu panggilan
teks lebih awal, dan isyarat yang terlewat tetap terbaca di putaran berikutnya. Bahasa Indonesia sehari-hari dan Jawa Semarang.
"""
from __future__ import annotations

from typing import Sequence

_ORANG = frozenset("kamu km kau lu lo elu loe kowe kon awakmu dia de ibumu bapakmu ortumu dasar si".split())
_HINA = frozenset("""jelek elek gendut gembrot lemu kurus krempeng pendek cebol bau dekil kucel kusam item ireng hitam miskin kere aneh lemah lemot
    lelet pesek gagap jijik malu maluin cengeng banci bencong gajah babi monyet pembantu pantes pantas kasihan""".split())
_TOLAK = frozenset("jangan ojo gak nggak ga ndak enggak usah siapa pergi minggir pindah".split())
_KAWAN = frozenset("""temenan temen teman kancan ajak ngajak diajak ikut melu dolanan main deket ngomong diundang bales suka butuh kelompok
    grup""".split())
_AWAS = frozenset("awas tunggu enteni besok nanti kalau nek sini berani wani diam jangan tak".split())
_AKIBAT = frozenset("""gerbang belakang pulang akibatnya habis lapor wadul uang duit jajanmu ribu bawa marah selamat sebarin fotomu banting robek buang
    kena rasa""".split())
_KUAT = frozenset("""cupu culun jijik dekil lemot tonjok hajar gebuk gebukin keroyok antemi antem pukulin bunuh babak belur ketularan keluarin
    diemin musuhin jauhin kapok malak palak""".split())
_PASANGAN = ((_ORANG, _HINA), (_TOLAK, _KAWAN), (_AWAS, _AKIBAT))


def ada_isyarat(kata: Sequence[str]) -> bool:
    """`kata`: token huruf kecil (sahabat.words.tokens) dari satu ucapan."""
    himpunan = set(kata)
    if himpunan & _KUAT:
        return True
    if himpunan & _HINA and any(k.endswith("mu") and len(k) > 4 for k in himpunan):      # "mukamu jelek", "rambutmu bau"
        return True
    return any(himpunan & kiri and himpunan & kanan for kiri, kanan in _PASANGAN)

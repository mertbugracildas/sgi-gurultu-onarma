import numpy as np

from src import filtreler as F
from src.gurultu import SEVIYELER, SINIFLAR, gurultu_ekle

SLAYT = np.array([
    [54, 52, 57, 55, 56, 52, 51],
    [50, 49, 51, 50, 52, 53, 58],
    [51, 204, 52, 52, 0, 57, 60],
    [48, 50, 51, 49, 53, 59, 63],
    [49, 51, 52, 55, 58, 64, 67],
    [50, 54, 57, 60, 63, 67, 70],
    [51, 55, 59, 62, 65, 69, 72]], dtype=np.float64)


def _dongu(g, k, fonk):
    r = k // 2
    p = np.pad(g, r, mode="symmetric")
    out = np.empty_like(g)
    for y in range(g.shape[0]):
        for x in range(g.shape[1]):
            out[y, x] = fonk(p[y:y + k, x:x + k].ravel())
    return out


def _adaptif_dongu(g, s_max):
    r_max = s_max // 2
    p = np.pad(g, r_max, mode="symmetric")
    out = np.empty_like(g)
    for y in range(g.shape[0]):
        for x in range(g.shape[1]):
            s = 3
            zxy = g[y, x]
            while True:
                r = s // 2
                w = p[y + r_max - r:y + r_max + r + 1, x + r_max - r:x + r_max + r + 1]
                zmin, zmax, zmed = w.min(), w.max(), np.median(w)
                if zmed - zmin > 0 and zmed - zmax < 0:
                    out[y, x] = zxy if (zxy - zmin > 0 and zxy - zmax < 0) else zmed
                    break
                s += 2
                if s > s_max:
                    out[y, x] = zmed
                    break
    return out


def _kontra(Q):
    return lambda w: ((w + 1) ** (Q + 1)).sum() / ((w + 1) ** Q).sum() - 1


DURUMLAR = [
    ("aritmetik 3", lambda g: F.aritmetik(g, 3), lambda g: _dongu(g, 3, np.mean)),
    ("aritmetik 5", lambda g: F.aritmetik(g, 5), lambda g: _dongu(g, 5, np.mean)),
    ("geometrik 3", lambda g: F.geometrik(g, 3), lambda g: _dongu(g, 3, lambda w: np.prod(w + 1) ** (1 / w.size) - 1)),
    ("harmonik 3", lambda g: F.harmonik(g, 3), lambda g: _dongu(g, 3, lambda w: w.size / (1 / (w + 1)).sum() - 1)),
    ("kontraharmonik Q=+1.5", lambda g: F.kontraharmonik(g, 3, 1.5), lambda g: _dongu(g, 3, _kontra(1.5))),
    ("kontraharmonik Q=-1.5", lambda g: F.kontraharmonik(g, 3, -1.5), lambda g: _dongu(g, 3, _kontra(-1.5))),
    ("medyan 3", lambda g: F.medyan(g, 3), lambda g: _dongu(g, 3, np.median)),
    ("medyan 5", lambda g: F.medyan(g, 5), lambda g: _dongu(g, 5, np.median)),
    ("en küçük 3", lambda g: F.en_kucuk(g, 3), lambda g: _dongu(g, 3, np.min)),
    ("en büyük 3", lambda g: F.en_buyuk(g, 3), lambda g: _dongu(g, 3, np.max)),
    ("orta nokta 3", lambda g: F.orta_nokta(g, 3), lambda g: _dongu(g, 3, lambda w: (w.max() + w.min()) / 2)),
    ("alfa-kırpılmış 5, d=6", lambda g: F.alfa_kirpilmis(g, 5, 6), lambda g: _dongu(g, 5, lambda w: np.sort(w)[3:-3].mean())),
    ("adaptif medyan Smax=7", lambda g: F.adaptif_medyan(g, 7), lambda g: _adaptif_dongu(g, 7)),
]


def main():
    rng = np.random.default_rng(0)
    rastgele = gurultu_ekle(rng.uniform(0, 255, (24, 31)).round(), "karma", SEVIYELER["karma"][2], rng)
    hata = 0
    for ad, hizli, dongu in DURUMLAR:
        for girdi_ad, g in [("slayt", SLAYT), ("rastgele", rastgele)]:
            fark = np.abs(hizli(g) - dongu(g)).max()
            durum = "GEÇTİ" if fark < 1e-6 else "KALDI"
            hata += durum == "KALDI"
            print(f"{ad:24s} {girdi_ad:9s} en büyük fark {fark:.2e}  {durum}")
    print(f"Slayt kontrolü: 204 merkezli 3x3 aritmetik ortalama = {F.aritmetik(SLAYT, 3)[2, 1]:.1f} (slayt 68 diyor; 606/9 = 67,3)")
    print(f"Slayt kontrolü: 204 merkezli 3x3 medyan = {F.medyan(SLAYT, 3)[2, 1]:.0f}, 0 merkezli = {F.medyan(SLAYT, 3)[2, 4]:.0f}")
    f = rng.uniform(0, 255, (64, 64)).round()
    for s in SINIFLAR:
        for sev in SEVIYELER[s]:
            g = gurultu_ekle(f, s, sev, rng)
            assert g.min() >= 0 and g.max() <= 255
    print("Gürültü üreticisi: 7 sınıf x 3 şiddet hatasız")
    print("TÜM TESTLER GEÇTİ" if hata == 0 else f"{hata} TEST KALDI")


if __name__ == "__main__":
    main()

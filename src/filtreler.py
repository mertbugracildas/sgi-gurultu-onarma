import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage as ndi

KENAR = "reflect"


def _pencereler(g, k):
    r = k // 2
    return sliding_window_view(np.pad(g, r, mode="symmetric"), (k, k)).reshape(*g.shape, k * k)


def aritmetik(g, k=3):
    return ndi.uniform_filter(g, k, mode=KENAR)


def geometrik(g, k=3):
    return np.exp(ndi.uniform_filter(np.log(g + 1.0), k, mode=KENAR)) - 1.0


def harmonik(g, k=3):
    return 1.0 / ndi.uniform_filter(1.0 / (g + 1.0), k, mode=KENAR) - 1.0


def kontraharmonik(g, k=3, Q=1.5):
    h = g + 1.0
    pay = ndi.uniform_filter(h ** (Q + 1), k, mode=KENAR)
    payda = ndi.uniform_filter(h ** Q, k, mode=KENAR)
    return pay / payda - 1.0


def medyan(g, k=3):
    return ndi.median_filter(g, k, mode=KENAR)


def en_kucuk(g, k=3):
    return ndi.minimum_filter(g, k, mode=KENAR)


def en_buyuk(g, k=3):
    return ndi.maximum_filter(g, k, mode=KENAR)


def orta_nokta(g, k=3):
    return 0.5 * (en_buyuk(g, k) + en_kucuk(g, k))


def alfa_kirpilmis(g, k=5, d=6):
    s = np.sort(_pencereler(g, k), axis=-1)
    return s[..., d // 2: k * k - d // 2].mean(axis=-1)


def adaptif_medyan(g, s_max=7):
    cikti = np.empty_like(g)
    bitti = np.zeros(g.shape, bool)
    for s in range(3, s_max + 1, 2):
        zmin, zmax, zmed = en_kucuk(g, s), en_buyuk(g, s), medyan(g, s)
        a_tamam = (zmed - zmin > 0) & (zmed - zmax < 0) & ~bitti
        b_tamam = (g - zmin > 0) & (g - zmax < 0)
        cikti[a_tamam] = np.where(b_tamam, g, zmed)[a_tamam]
        bitti |= a_tamam
    cikti[~bitti] = zmed[~bitti]
    return cikti


def tepe_bul(g, merkez_yaricap=None, esik=2.5, en_fazla=4):
    M, N = g.shape
    w = np.outer(np.hanning(M), np.hanning(N))
    L = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2((g - g.mean()) * w))))
    fark = L - ndi.median_filter(L, 15, mode=KENAR)
    cy, cx = M // 2, N // 2
    yy, xx = np.mgrid[0:M, 0:N]
    if merkez_yaricap is None:
        merkez_yaricap = 0.04 * min(M, N)
    fark[(yy - cy) ** 2 + (xx - cx) ** 2 <= merkez_yaricap ** 2] = 0
    fark[:, cx] = 0
    fark[cy, :] = 0
    skor = float(fark.max())
    yerel_max = (fark == ndi.maximum_filter(fark, 7)) & (fark > esik)
    adaylar = sorted(zip(*np.nonzero(yerel_max)), key=lambda p: -fark[p])
    tepeler = []
    for v, u in adaylar:
        if v < cy or (v == cy and u < cx):
            continue
        tepeler.append((int(v), int(u)))
        if len(tepeler) == en_fazla:
            break
    return tepeler, skor


def centik(g, D0=4.0, n=2, esik=2.5):
    M, N = g.shape
    tepeler, _ = tepe_bul(g, esik=esik)
    if not tepeler:
        return g.copy()
    yy, xx = np.mgrid[0:M, 0:N].astype(np.float64)
    cy, cx = M // 2, N // 2
    H = np.ones((M, N))
    for v, u in tepeler:
        for (pv, pu) in [(v, u), (2 * cy - v, 2 * cx - u)]:
            D = np.sqrt((yy - pv) ** 2 + (xx - pu) ** 2)
            H *= 1.0 / (1.0 + (D0 / np.maximum(D, 1e-6)) ** (2 * n))
    G = np.fft.fftshift(np.fft.fft2(g))
    return np.real(np.fft.ifft2(np.fft.ifftshift(G * H)))


FONKSIYONLAR = {
    "aritmetik": aritmetik, "geometrik": geometrik, "harmonik": harmonik,
    "kontraharmonik": kontraharmonik, "medyan": medyan, "en_kucuk": en_kucuk,
    "en_buyuk": en_buyuk, "orta_nokta": orta_nokta, "alfa_kirpilmis": alfa_kirpilmis,
    "adaptif_medyan": adaptif_medyan, "centik": centik,
}


def _c(ad, **p):
    return {"ad": ad, **p}


ADAYLAR = {
    "yok": [],
    "aritmetik_3": [_c("aritmetik", k=3)],
    "aritmetik_5": [_c("aritmetik", k=5)],
    "aritmetik_7": [_c("aritmetik", k=7)],
    "geometrik_3": [_c("geometrik", k=3)],
    "geometrik_5": [_c("geometrik", k=5)],
    "harmonik_3": [_c("harmonik", k=3)],
    "kontraharmonik_3_Q+1.5": [_c("kontraharmonik", k=3, Q=1.5)],
    "kontraharmonik_3_Q-1.5": [_c("kontraharmonik", k=3, Q=-1.5)],
    "medyan_3": [_c("medyan", k=3)],
    "medyan_5": [_c("medyan", k=5)],
    "medyan_7": [_c("medyan", k=7)],
    "en_kucuk_3": [_c("en_kucuk", k=3)],
    "en_buyuk_3": [_c("en_buyuk", k=3)],
    "orta_nokta_3": [_c("orta_nokta", k=3)],
    "orta_nokta_5": [_c("orta_nokta", k=5)],
    "alfa_kirpilmis_5_d6": [_c("alfa_kirpilmis", k=5, d=6)],
    "alfa_kirpilmis_5_d12": [_c("alfa_kirpilmis", k=5, d=12)],
    "adaptif_medyan_7": [_c("adaptif_medyan", s_max=7)],
    "adaptif_medyan_11": [_c("adaptif_medyan", s_max=11)],
    "centik": [_c("centik")],
    "centik+aritmetik_3": [_c("centik"), _c("aritmetik", k=3)],
    "adaptif_medyan_7+aritmetik_3": [_c("adaptif_medyan", s_max=7), _c("aritmetik", k=3)],
    "adaptif_medyan_7+alfa_kirpilmis_5_d6": [_c("adaptif_medyan", s_max=7), _c("alfa_kirpilmis", k=5, d=6)],
}


def uygula(g, ad):
    h = g.astype(np.float64)
    for adim in ADAYLAR[ad]:
        p = {k: v for k, v in adim.items() if k != "ad"}
        h = FONKSIYONLAR[adim["ad"]](h, **p)
    return np.clip(h, 0, 255)

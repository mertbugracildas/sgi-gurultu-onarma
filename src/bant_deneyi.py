import argparse
import os

import numpy as np
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from .deney import TOHUM, _yollar, goruntu_oku
from .filtreler import centik, tepe_bul
from .gurultu import SEVIYELER, SINIFLAR, gurultu_ekle

GENISLIKLER = [4, 8, 16]


def _uzaklik(shape):
    M, N = shape
    y, x = np.mgrid[0:M, 0:N].astype(np.float64)
    return np.hypot(y - M // 2, x - N // 2)


def bant_maskesi(shape, D0, W, tur, n=2):
    D = _uzaklik(shape)
    if tur == "ideal":
        return np.where(np.abs(D - D0) <= W / 2, 0.0, 1.0)
    fark = D ** 2 - D0 ** 2
    fark = np.where(np.abs(fark) < 1e-9, 1e-9, fark)
    DW = np.maximum(D * W, 1e-9)
    if tur == "butterworth":
        return 1.0 / (1.0 + (DW / fark) ** (2 * n))
    if tur == "gauss":
        return 1.0 - np.exp(-(fark / DW) ** 2)
    raise ValueError(tur)


def bant_durduran(g, W, tur):
    tepeler, _ = tepe_bul(g)
    if not tepeler:
        return g.copy()
    M, N = g.shape
    H = np.ones((M, N))
    for D0 in sorted({round(float(np.hypot(v - M // 2, u - N // 2)), 1) for v, u in tepeler}):
        H *= bant_maskesi((M, N), D0, W, tur)
    G = np.fft.fftshift(np.fft.fft2(g))
    return np.real(np.fft.ifft2(np.fft.ifftshift(G * H)))


def yontemler():
    y = {"gurultulu": lambda g: g, "centik": centik}
    for tur in ["ideal", "butterworth", "gauss"]:
        for W in GENISLIKLER:
            y[f"bant_{tur}_W{W}"] = (lambda t, w: lambda g: bant_durduran(g, w, t))(tur, W)
    return y


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--veri", default="data/Set12")
    p.add_argument("--cikti", default="sonuclar")
    p.add_argument("--tekrar", type=int, default=2, help="doğrulama deneyindekiyle aynı olmalı")
    a = p.parse_args()
    if os.path.normpath(a.veri) != os.path.normpath("data/Set12"):
        raise SystemExit("Bu deneme yalnızca doğrulama kümesinde (data/Set12) çalıştırılır.")
    os.makedirs(a.cikti, exist_ok=True)

    sinif = "periyodik"
    satirlar = []
    for gi, yol in enumerate(_yollar(a.veri, None)):
        f = goruntu_oku(yol)
        for li, seviye in enumerate(SEVIYELER[sinif]):
            for t in range(a.tekrar):
                rng = np.random.default_rng([TOHUM["dogrulama"], gi, SINIFLAR.index(sinif), li, t])
                g = gurultu_ekle(f, sinif, seviye, rng)
                for ad, fonk in yontemler().items():
                    h = np.clip(fonk(g.astype(np.float64)), 0, 255)
                    satirlar.append(dict(goruntu=os.path.basename(yol), seviye=li, genlik=seviye, tekrar=t,
                                         yontem=ad,
                                         psnr=peak_signal_noise_ratio(f, h, data_range=255),
                                         ssim=structural_similarity(f, h, data_range=255)))
    df = pd.DataFrame(satirlar)
    df.to_csv(os.path.join(a.cikti, "bant_deneyi_ornek_bazli.csv"), index=False)

    ozet = df.pivot_table(index="yontem", columns="genlik", values="psnr", aggfunc="mean")
    ozet.columns = [f"psnr_genlik{c}" for c in ozet.columns]
    ozet["psnr_tumu"] = df.groupby("yontem").psnr.mean()
    ozet["ssim_tumu"] = df.groupby("yontem").ssim.mean()
    ozet = ozet.sort_values("psnr_tumu", ascending=False)
    ozet.round(4).to_csv(os.path.join(a.cikti, "bant_deneyi_ozet.csv"))

    pd.set_option("display.width", 200)
    print(f"Set12 periyodik: {df.goruntu.nunique()} görüntü x 3 genlik x {a.tekrar} tekrar = "
          f"{len(df) // len(yontemler())} örnek. Ortalama PSNR (dB) / SSIM:")
    print(ozet.round(3).to_string())


if __name__ == "__main__":
    main()

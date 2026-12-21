import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from .deney import goruntu_oku
from .filtreler import tepe_bul, uygula
from .gurultu import SEVIYELER, SINIFLAR, gurultu_ekle

ETIKET = {"gauss": "Gauss", "duzgun": "Düzgün", "tuz": "Tuz", "biber": "Biber",
          "tuz_biber": "Tuz-biber", "periyodik": "Periyodik", "karma": "Karma"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def _duz_bolge(f, b=32):
    m = ndi.uniform_filter(f, b)
    v = ndi.uniform_filter(f ** 2, b) - m ** 2
    v[(m < 80) | (m > 180)] = np.inf
    v[:b, :] = v[-b:, :] = np.inf
    v[:, :b] = v[:, -b:] = np.inf
    y, x = np.unravel_index(np.argmin(v), v.shape)
    return slice(y - b // 2, y + b // 2), slice(x - b // 2, x + b // 2)


def gurultu_ornekleri(f, yol):
    rng = np.random.default_rng(7)
    ys, xs = _duz_bolge(f)
    fig, ax = plt.subplots(2, 8, figsize=(16, 4.4))
    gs = [("Temiz", f)] + [(ETIKET[s], gurultu_ekle(f, s, SEVIYELER[s][1], rng)) for s in SINIFLAR]
    for i, (ad, g) in enumerate(gs):
        ax[0, i].imshow(g, cmap="gray", vmin=0, vmax=255)
        ax[0, i].add_patch(plt.Rectangle((xs.start, ys.start), 32, 32, fill=False, ec="#d03b3b", lw=1))
        ax[0, i].set_title(ad)
        ax[0, i].axis("off")
        ax[1, i].hist(g[ys, xs].ravel(), bins=64, range=(0, 255), color="#3b6fb6")
        ax[1, i].set_yticks([])
        ax[1, i].set_xticks([0, 128, 255])
    ax[1, 0].set_ylabel("Düz bölge\nhistogramı")
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def spektrum(f, yol):
    rng = np.random.default_rng(3)
    g = gurultu_ekle(f, "periyodik", SEVIYELER["periyodik"][1], rng)
    tepeler, skor = tepe_bul(g)
    L = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean()))))
    h = uygula(g, "centik")
    Lh = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(h - h.mean()))))
    M, N = g.shape
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.8))
    ax[0].imshow(g, cmap="gray", vmin=0, vmax=255); ax[0].set_title("Periyodik gürültülü")
    ax[1].imshow(L, cmap="gray"); ax[1].set_title(f"Spektrum (tepe skoru {skor:.1f})")
    for v, u in tepeler:
        for pv, pu in [(v, u), (M - v, N - u)]:
            ax[1].add_patch(plt.Circle((pu, pv), 6, fill=False, ec="#d03b3b", lw=1.2))
    ax[2].imshow(Lh, cmap="gray"); ax[2].set_title("Çentik sonrası spektrum")
    ax[3].imshow(h, cmap="gray", vmin=0, vmax=255); ax[3].set_title("Onarılmış")
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def isi_haritasi(cikti, yol):
    t = pd.read_csv(os.path.join(cikti, "dogrulama_psnr_tablosu.csv"), index_col=0)
    t = t.drop(index="yok").loc[:, SINIFLAR]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(t) + 1.5))
    im = ax.imshow(t.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(SINIFLAR)), [ETIKET[s] for s in SINIFLAR], rotation=35, ha="right")
    ax.set_yticks(range(len(t)), t.index)
    for j in range(t.shape[1]):
        i = int(np.argmax(t.values[:, j]))
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="#d03b3b", lw=1.5))
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.values[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                    color="white" if v > np.nanpercentile(t.values, 70) else "#222")
    fig.colorbar(im, ax=ax, label="Ortalama PSNR (dB)")
    ax.set_title("Doğrulama: filtre × gürültü türü (kırmızı çerçeve = sütunun en iyisi)")
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def karisiklik(cikti, yol):
    p = os.path.join(cikti, "test_karisiklik.csv")
    if not os.path.exists(p):
        p = os.path.join(cikti, "dogrulama_karisiklik.csv")
        baslik = "Doğrulama (OOF) karışıklık matrisi"
    else:
        baslik = "Test karışıklık matrisi"
    km = pd.read_csv(p, index_col=0).loc[SINIFLAR, SINIFLAR]
    oran = km.values / km.values.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(oran, cmap="Blues", vmin=0, vmax=1)
    et = [ETIKET[s] for s in SINIFLAR]
    ax.set_xticks(range(7), et, rotation=40, ha="right")
    ax.set_yticks(range(7), et)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    for i in range(7):
        for j in range(7):
            if km.values[i, j]:
                ax.text(j, i, km.values[i, j], ha="center", va="center", fontsize=8,
                        color="white" if oran[i, j] > 0.6 else "#222")
    ax.set_title(baslik)
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def bagimsiz_karsilastirma(cikti, yol):
    p1, p2 = (os.path.join(cikti, f"bagimsiz_{v}_karisiklik.csv") for v in ("v1", "v2"))
    if not (os.path.exists(p1) and os.path.exists(p2)):
        return False
    oz = pd.read_csv(os.path.join(cikti, "bagimsiz_v1_v2.csv"), index_col=0)
    tuz = pd.read_csv(os.path.join(cikti, "bagimsiz_tuz_orani.csv"), index_col=0)
    et = [ETIKET[s] for s in SINIFLAR]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1, 1, 0.7]})
    for a, p, v in [(ax[0], p1, "v1"), (ax[1], p2, "v2")]:
        km = pd.read_csv(p, index_col=0).loc[SINIFLAR, SINIFLAR]
        oran = km.values / km.values.sum(1, keepdims=True)
        a.imshow(oran, cmap="Blues", vmin=0, vmax=1)
        a.set_xticks(range(7), et, rotation=40, ha="right")
        a.set_yticks(range(7), et)
        a.set_xlabel("Tahmin")
        a.set_ylabel("Gerçek")
        for i in range(7):
            for j in range(7):
                if km.values[i, j]:
                    a.text(j, i, km.values[i, j], ha="center", va="center", fontsize=8,
                           color="white" if oran[i, j] > 0.6 else "#222")
        a.set_title(f"Kodak24, tanıyıcı {v}: tanıma %{100 * oz.loc[v, 'tanima']:.1f}, "
                    f"PSNR {oz.loc[v, 'psnr_adaptif']:.2f} dB", fontsize=9)
    x = np.arange(2)
    for k, (v, renk) in enumerate([("v1", "#9db8dc"), ("v2", "#3b6fb6")]):
        ax[2].bar(x + (k - 0.5) * 0.36, 100 * tuz.loc[v].values, 0.34, color=renk, label=v)
        for xi, val in zip(x, tuz.loc[v].values):
            ax[2].text(xi + (k - 0.5) * 0.36, 100 * val + 1, f"%{100 * val:.0f}", ha="center", fontsize=8)
    ax[2].set_xticks(x, ["Parlak alan ≤ %5", "Parlak alan > %5"])
    ax[2].set_ylabel("Gauss/düzgün gürültünün 'tuz' sanılma oranı (%)")
    ax[2].legend(frameon=False)
    ax[2].set_title("Kısayolun etkisi (Kodak24)", fontsize=9)
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)
    return True


def onarim_ornekleri(f, cikti, yol):
    secim = json.load(open(os.path.join(cikti, "secim.json")))
    rng = np.random.default_rng(11)
    siniflar = ["gauss", "periyodik", "karma"]
    fig, ax = plt.subplots(len(siniflar), 4, figsize=(11, 3 * len(siniflar)))
    from skimage.metrics import peak_signal_noise_ratio as psnr
    for i, s in enumerate(siniflar):
        g = gurultu_ekle(f, s, SEVIYELER[s][2], rng)
        tek = uygula(g, secim["tek_filtre"])
        ada = uygula(g, secim["sinif_filtre"][s])
        for j, (ad, im) in enumerate([("Temiz", f), (f"{ETIKET[s]} (ağır)", g),
                                       (f"Tek filtre: {secim['tek_filtre']}", tek),
                                       (f"Adaptif: {secim['sinif_filtre'][s]}", ada)]):
            ax[i, j].imshow(im, cmap="gray", vmin=0, vmax=255)
            alt = "" if j == 0 else f"\nPSNR {psnr(f, im, data_range=255):.2f} dB"
            ax[i, j].set_title(ad + alt, fontsize=8)
            ax[i, j].axis("off")
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--veri", default="data/Set12")
    p.add_argument("--goruntu", default=None, help="örneklerde kullanılacak görüntü (varsayılan: klasördeki ilk)")
    p.add_argument("--cikti", default="sonuclar")
    a = p.parse_args()
    klasor = os.path.join(a.cikti, "sekiller")
    os.makedirs(klasor, exist_ok=True)
    f = goruntu_oku(a.goruntu or sorted(glob.glob(os.path.join(a.veri, "*.png")))[0])
    gurultu_ornekleri(f, os.path.join(klasor, "1_gurultu_ornekleri.png"))
    spektrum(f, os.path.join(klasor, "2_spektrum_centik.png"))
    isi_haritasi(a.cikti, os.path.join(klasor, "3_psnr_isi_haritasi.png"))
    karisiklik(a.cikti, os.path.join(klasor, "4_karisiklik.png"))
    onarim_ornekleri(f, a.cikti, os.path.join(klasor, "5_onarim_ornekleri.png"))
    bagimsiz_karsilastirma(a.cikti, os.path.join(klasor, "6_kodak_v1_v2.png"))
    print(f"Şekiller yazıldı: {klasor}")


if __name__ == "__main__":
    main()

"""Sunum demosu: bir görüntüde gürültü türünü tanır, uygun filtreyi seçip uygular.

  # Temiz görüntüye gürültü ekleyip dene (PSNR de yazılır):
  python -m src.demo --goruntu data/Set12/05.png --gurultu tuz_biber --seviye 2
  # Zaten gürültülü bir görüntüde:
  python -m src.demo --goruntu bozuk.png
  # BSD68 testindeki eski tanıyıcıyla karşılaştırmak için: --surum v1
Çıktı: demo_cikti.png (gürültülü | onarılmış [| temiz]) ve ekranda tanıma olasılıkları.
"""
import argparse
import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr

from .deney import goruntu_oku
from .filtreler import uygula
from .gurultu import SEVIYELER, SINIFLAR, gurultu_ekle
from .tanima import SURUMLER, oznitelik


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--goruntu", required=True)
    p.add_argument("--gurultu", choices=SINIFLAR, default=None)
    p.add_argument("--seviye", type=int, default=1, choices=[0, 1, 2], help="0 hafif, 1 orta, 2 ağır")
    p.add_argument("--model", default="sonuclar")
    p.add_argument("--cikti", default="demo_cikti.png")
    p.add_argument("--tohum", type=int, default=0)
    p.add_argument("--surum", choices=["v1", "v2"], default="v2",
                   help="tanıyıcı: v2 (varsayılan, oran_255/oran_0 yok) ya da v1 (BSD68 testindeki sürüm)")
    a = p.parse_args()

    secim = json.load(open(os.path.join(a.model, "secim.json")))
    agac = joblib.load(os.path.join(a.model, "tanima_agaci_v2.joblib" if a.surum == "v2" else "tanima_agaci.joblib"))
    f = goruntu_oku(a.goruntu)
    if a.gurultu:
        g = gurultu_ekle(f, a.gurultu, SEVIYELER[a.gurultu][a.seviye], np.random.default_rng(a.tohum))
    else:
        g, f = f, None

    oz = oznitelik(g)
    olas = agac.predict_proba(np.array([[oz[k] for k in SURUMLER[a.surum]]]))[0]
    tahmin = agac.classes_[olas.argmax()]
    filtre = secim["sinif_filtre"][tahmin]
    h = uygula(g, filtre)

    print("Öznitelikler:", {k: round(v, 4) for k, v in oz.items()})
    for s, o in sorted(zip(agac.classes_, olas), key=lambda t: -t[1]):
        if o > 0:
            print(f"  {s:10s} {o:.2f}")
    print(f"Tahmin edilen gürültü: {tahmin}" + (f"  (gerçek: {a.gurultu})" if a.gurultu else ""))
    print(f"Tanıyıcı: {a.surum}  |  Seçilen filtre: {filtre}")
    paneller = [(f"Girdi" + (f" ({a.gurultu})" if a.gurultu else ""), g), (f"Onarılmış: {filtre}", h)]
    if f is not None:
        print(f"PSNR: gürültülü {psnr(f, g, data_range=255):.2f} dB -> onarılmış {psnr(f, h, data_range=255):.2f} dB")
        paneller = [(paneller[0][0] + f"\n{psnr(f, g, data_range=255):.2f} dB", g),
                    (paneller[1][0] + f"\n{psnr(f, h, data_range=255):.2f} dB", h), ("Temiz", f)]
    fig, ax = plt.subplots(1, len(paneller), figsize=(4 * len(paneller), 4.3))
    for a_, (ad, im) in zip(ax, paneller):
        a_.imshow(im, cmap="gray", vmin=0, vmax=255)
        a_.set_title(ad, fontsize=9)
        a_.axis("off")
    fig.suptitle(f"Tanınan gürültü ({a.surum}): {tahmin} (olasılık {olas.max():.2f})")
    fig.tight_layout()
    fig.savefig(a.cikti, dpi=130)
    print(f"Kaydedildi: {a.cikti}")


if __name__ == "__main__":
    main()

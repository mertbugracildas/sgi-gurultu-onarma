import argparse
import glob
import json
import os
import time
from multiprocessing import Pool

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from .filtreler import ADAYLAR, uygula
from .gurultu import SEVIYELER, SINIFLAR, gurultu_ekle
from .tanima import OZNITELIKLER, SURUMLER, oznitelik, siniflandirici_olustur

TOHUM = {"dogrulama": 42, "test": 2026, "bagimsiz": 7}


def goruntu_oku(yol, kucult=None):
    im = Image.open(yol).convert("L")
    if kucult:
        im = im.resize((im.width // kucult, im.height // kucult), Image.BILINEAR)
    return np.asarray(im, dtype=np.float64)


def _isle(is_):
    yol, gi, sinif, li, tekrar, taban, kucult, filtreler = is_
    f = goruntu_oku(yol, kucult)
    rng = np.random.default_rng([taban, gi, SINIFLAR.index(sinif), li, tekrar])
    g = gurultu_ekle(f, sinif, SEVIYELER[sinif][li], rng)
    anahtar = dict(goruntu=os.path.basename(yol), sinif=sinif, seviye=li, tekrar=tekrar)
    satirlar = []
    for ad in filtreler:
        h = uygula(g, ad)
        satirlar.append(dict(**anahtar, filtre=ad,
                             psnr=peak_signal_noise_ratio(f, h, data_range=255),
                             ssim=structural_similarity(f, h, data_range=255)))
    return satirlar, dict(**anahtar, **oznitelik(g))


def calistir(yollar, taban, tekrar, kucult, is_sayisi, filtreler=None):
    filtreler = filtreler or list(ADAYLAR)
    isler = [(y, gi, s, li, t, taban, kucult, filtreler)
             for gi, y in enumerate(yollar) for s in SINIFLAR
             for li in range(len(SEVIYELER[s])) for t in range(tekrar)]
    print(f"{len(yollar)} görüntü, {len(isler)} bozuk örnek, {len(filtreler)} filtre "
          f"-> {len(isler) * len(filtreler)} onarım")
    t0 = time.time()
    with Pool(is_sayisi or os.cpu_count()) as p:
        sonuc = []
        for i, r in enumerate(p.imap_unordered(_isle, isler, chunksize=4), 1):
            sonuc.append(r)
            if i % max(1, len(isler) // 10) == 0:
                print(f"  {i}/{len(isler)}  ({time.time() - t0:.0f} sn)", flush=True)
    filtre_df = pd.DataFrame([s for r, _ in sonuc for s in r])
    ozn_df = pd.DataFrame([o for _, o in sonuc])
    return filtre_df, ozn_df


def _yollar(veri, en_fazla):
    yollar = sorted(glob.glob(os.path.join(veri, "*.png")))
    if not yollar:
        raise SystemExit(f"{veri} içinde .png bulunamadı")
    return yollar[:en_fazla] if en_fazla else yollar


def dogrulama(a):
    os.makedirs(a.cikti, exist_ok=True)
    fdf, odf = calistir(_yollar(a.veri, a.en_fazla), TOHUM["dogrulama"], a.tekrar, a.kucult, a.is_sayisi)
    fdf.to_csv(os.path.join(a.cikti, "dogrulama_filtre.csv"), index=False)
    odf.to_csv(os.path.join(a.cikti, "dogrulama_oznitelik.csv"), index=False)

    tablo = fdf.groupby(["sinif", "filtre"])[["psnr", "ssim"]].mean().reset_index()
    secim = {s: tablo[tablo.sinif == s].sort_values("psnr").iloc[-1].filtre for s in SINIFLAR}
    tek = fdf.groupby("filtre").psnr.mean().idxmax()
    tablo.pivot(index="filtre", columns="sinif", values="psnr")[SINIFLAR].round(2).to_csv(
        os.path.join(a.cikti, "dogrulama_psnr_tablosu.csv"))

    from sklearn.tree import export_text
    model = siniflandirici_olustur().fit(odf[OZNITELIKLER].values, odf.sinif.values)
    joblib.dump(model, os.path.join(a.cikti, "tanima_agaci.joblib"))
    with open(os.path.join(a.cikti, "tanima_agaci.txt"), "w") as fp:
        fp.write(export_text(model, feature_names=OZNITELIKLER, decimals=3))
    json.dump({"sinif_filtre": secim, "tek_filtre": tek, "goruntu_sayisi": int(odf.goruntu.nunique()),
               "tekrar": a.tekrar},
              open(os.path.join(a.cikti, "secim.json"), "w"), indent=2, ensure_ascii=False)

    print("\n=== DOĞRULAMA: SEÇİLEN FİLTRELER ===")
    for s in SINIFLAR:
        print(f"  {s:10s} -> {secim[s]:38s} PSNR {tablo[(tablo.sinif == s) & (tablo.filtre == secim[s])].psnr.iloc[0]:.2f}")
    print(f"  Tek filtre taban çizgisi: {tek}")
    analiz(a)


ANAHTAR = ["goruntu", "sinif", "seviye", "tekrar"]
YONTEMLER = ["gurultulu", "tek_filtre", "adaptif", "kahin", "tavan"]


def oof_tahmin(odf, oz=OZNITELIKLER):
    from sklearn.model_selection import GroupKFold
    X, y, grup = odf[oz].values, odf.sinif.values, odf.goruntu.values
    oof = np.empty(len(y), dtype=object)
    n_kat = min(5, len(set(grup)))
    for tr, va in GroupKFold(n_kat).split(X, y, grup):
        oof[va] = siniflandirici_olustur().fit(X[tr], y[tr]).predict(X[va])
    return oof, n_kat


def sistem_tablosu(fdf, odf, secim):
    k = ANAHTAR
    df = odf[k + ["tahmin"]].copy()
    sec = secim["sinif_filtre"]
    df["f_gurultulu"], df["f_tek_filtre"] = "yok", secim["tek_filtre"]
    df["f_adaptif"], df["f_kahin"] = df.tahmin.map(sec), df.sinif.map(sec)
    for ad in ["gurultulu", "tek_filtre", "adaptif", "kahin"]:
        m = df[k + ["f_" + ad]].merge(fdf, left_on=k + ["f_" + ad], right_on=k + ["filtre"], how="left")
        df["psnr_" + ad], df["ssim_" + ad] = m.psnr.values, m.ssim.values
    tavan = fdf.groupby(k)[["psnr", "ssim"]].max().add_suffix("_tavan").reset_index()
    df = df.merge(tavan, on=k)
    df["dogru"] = df.sinif == df.tahmin

    def _ozet(gr):
        r = {f"psnr_{y}": gr[f"psnr_{y}"].mean() for y in YONTEMLER}
        r.update({f"ssim_{y}": gr[f"ssim_{y}"].mean() for y in YONTEMLER})
        r["tanima"], r["n"] = gr.dogru.mean(), len(gr)
        return pd.Series(r)
    ozet = pd.DataFrame({s: _ozet(df[df.sinif == s]) for s in SINIFLAR}).T
    ozet.loc["TUMU"] = _ozet(df)
    seviye = pd.DataFrame({(s, l): _ozet(g) for (s, l), g in df.groupby(["sinif", "seviye"])}).T

    yanlis = df[~df.dogru]
    maliyet = (yanlis.assign(kayip=yanlis.psnr_kahin - yanlis.psnr_adaptif)
               .groupby(["sinif", "tahmin"]).agg(n=("kayip", "size"), ort_kayip_db=("kayip", "mean"),
                                                 en_kotu_db=("kayip", "max")).reset_index()
               .sort_values("n", ascending=False))
    return df, ozet, seviye, maliyet


def _yaz(onek, cikti, df, ozet, seviye, maliyet):
    from sklearn.metrics import confusion_matrix
    df.to_csv(os.path.join(cikti, f"{onek}_ornek_bazli.csv"), index=False)
    ozet.round(4).to_csv(os.path.join(cikti, f"{onek}_ozet.csv"))
    seviye.round(4).to_csv(os.path.join(cikti, f"{onek}_ozet_seviye.csv"))
    maliyet.round(3).to_csv(os.path.join(cikti, f"{onek}_hata_maliyeti.csv"), index=False)
    km = pd.DataFrame(confusion_matrix(df.sinif, df.tahmin, labels=SINIFLAR), index=SINIFLAR, columns=SINIFLAR)
    km.to_csv(os.path.join(cikti, f"{onek}_karisiklik.csv"))
    pd.set_option("display.width", 200)
    print(ozet[[f"psnr_{y}" for y in YONTEMLER] + ["tanima", "n"]].astype(float).round(2).to_string())
    print("\nKarışıklık matrisi (satır gerçek, sütun tahmin):")
    print(km.to_string())
    print("\nYanlış tanımanın PSNR maliyeti (kâhin - adaptif, dB):")
    print(maliyet.round(2).to_string(index=False) if len(maliyet) else "  yanlış tanıma yok")


def analiz(a):
    fdf = pd.read_csv(os.path.join(a.cikti, "dogrulama_filtre.csv"))
    odf = pd.read_csv(os.path.join(a.cikti, "dogrulama_oznitelik.csv"))
    secim = json.load(open(os.path.join(a.cikti, "secim.json")))
    odf["tahmin"], n_kat = oof_tahmin(odf)
    odf.to_csv(os.path.join(a.cikti, "dogrulama_oznitelik.csv"), index=False)
    print(f"\n=== DOĞRULAMA: SİSTEM (tanıma OOF, {n_kat} kat, görüntü bazlı) — PSNR dB ===")
    _yaz("dogrulama", a.cikti, *sistem_tablosu(fdf, odf, secim))


def test(a):
    kilit = os.path.join(a.cikti, "test.kilit")
    if os.path.exists(kilit):
        raise SystemExit(f"Test daha önce açılmış ({kilit}). Test yalnızca bir kez çalıştırılır.")
    secim = json.load(open(os.path.join(a.cikti, "secim.json")))
    model = joblib.load(os.path.join(a.cikti, "tanima_agaci.joblib"))
    open(kilit, "w").write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")

    fdf, odf = calistir(_yollar(a.veri, a.en_fazla), TOHUM["test"], 1, a.kucult, a.is_sayisi)
    fdf.to_csv(os.path.join(a.cikti, "test_filtre.csv"), index=False)
    odf["tahmin"] = model.predict(odf[OZNITELIKLER].values)
    odf.to_csv(os.path.join(a.cikti, "test_oznitelik.csv"), index=False)
    print("\n=== TEST ÖZETİ — PSNR dB ===")
    _yaz("test", a.cikti, *sistem_tablosu(fdf, odf, secim))


def duzeltme(a):
    from sklearn.tree import export_text
    fdf = pd.read_csv(os.path.join(a.cikti, "dogrulama_filtre.csv"))
    odf = pd.read_csv(os.path.join(a.cikti, "dogrulama_oznitelik.csv"))
    secim = json.load(open(os.path.join(a.cikti, "secim.json")))
    oz = SURUMLER["v2"]
    model = siniflandirici_olustur().fit(odf[oz].values, odf.sinif.values)
    joblib.dump(model, os.path.join(a.cikti, "tanima_agaci_v2.joblib"))
    with open(os.path.join(a.cikti, "tanima_agaci_v2.txt"), "w") as fp:
        fp.write(export_text(model, feature_names=oz, decimals=3))
    satirlar = {}
    for surum in ["v1", "v2"]:
        o = odf.copy()
        o["tahmin"], n_kat = oof_tahmin(o, SURUMLER[surum])
        df, ozet, seviye, maliyet = sistem_tablosu(fdf, o, secim)
        satirlar[surum] = ozet.loc["TUMU"]
        if surum == "v2":
            print(f"\n=== DOĞRULAMA (Set12, OOF {n_kat} kat): v2 tanıyıcı ===")
            _yaz("dogrulama_v2", a.cikti, df, ozet, seviye, maliyet)
    k = pd.DataFrame(satirlar).T[["psnr_tek_filtre", "psnr_adaptif", "psnr_kahin", "tanima"]].astype(float)
    k.round(4).to_csv(os.path.join(a.cikti, "dogrulama_v1_v2.csv"))
    print("\n=== DOĞRULAMA: v1 vs v2 (TÜMÜ) ===")
    print(k.round(3).to_string())


def _parlaklik(yollar, kucult=None, esik=225):
    return {os.path.basename(y): float((goruntu_oku(y, kucult) > esik).mean()) for y in yollar}


def bagimsiz(a):
    kilit = os.path.join(a.cikti, "bagimsiz.kilit")
    if os.path.exists(kilit):
        raise SystemExit(f"Bağımsız küme daha önce açılmış ({kilit}). Yalnızca bir kez çalıştırılır.")
    secim = json.load(open(os.path.join(a.cikti, "secim.json")))
    modeller = {"v1": joblib.load(os.path.join(a.cikti, "tanima_agaci.joblib")),
                "v2": joblib.load(os.path.join(a.cikti, "tanima_agaci_v2.joblib"))}
    open(kilit, "w").write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")

    yollar = _yollar(a.veri, a.en_fazla)
    fdf, odf = calistir(yollar, TOHUM["bagimsiz"], 1, a.kucult, a.is_sayisi)
    fdf.to_csv(os.path.join(a.cikti, "bagimsiz_filtre.csv"), index=False)
    parlak = _parlaklik(yollar, a.kucult)
    odf["parlak_oran"] = odf.goruntu.map(parlak)
    ozetler, tuz = {}, {}
    for surum, model in modeller.items():
        odf["tahmin_" + surum] = model.predict(odf[SURUMLER[surum]].values)
        o = odf.assign(tahmin=odf["tahmin_" + surum])
        print(f"\n=== KODAK24: {surum} tanıyıcı — PSNR dB ===")
        df, ozet, seviye, maliyet = sistem_tablosu(fdf, o, secim)
        _yaz(f"bagimsiz_{surum}", a.cikti, df, ozet, seviye, maliyet)
        ozetler[surum] = ozet.loc["TUMU"]
        g = o[o.sinif.isin(["gauss", "duzgun"])]
        grup = pd.cut(g.parlak_oran, [-1, .05, 1], labels=["parlak<=%5", "parlak>%5"])
        tuz[surum] = (g.tahmin == "tuz").groupby(grup, observed=False).mean()
    odf.to_csv(os.path.join(a.cikti, "bagimsiz_oznitelik.csv"), index=False)

    k = pd.DataFrame(ozetler).T[["psnr_gurultulu", "psnr_tek_filtre", "psnr_adaptif", "psnr_kahin",
                                  "psnr_tavan", "tanima"]].astype(float)
    k.round(4).to_csv(os.path.join(a.cikti, "bagimsiz_v1_v2.csv"))
    t = pd.DataFrame(tuz).T
    n = pd.cut(odf[odf.sinif.isin(["gauss", "duzgun"])].parlak_oran, [-1, .05, 1]).value_counts().sort_index().values
    print("\n=== KODAK24 KARŞILAŞTIRMA (ön kayıt 2) ===")
    print(f"Parlak alanı %5'ten fazla görüntü: {sum(v > .05 for v in parlak.values())}/{len(parlak)}")
    print("Birincil ölçüt ve tanıma (TÜMÜ):")
    print(k.round(3).to_string())
    print(f"\nGauss/düzgün -> 'tuz' oranı (örnek sayısı: parlak<=%5 {n[0]}, parlak>%5 {n[1]}):")
    print(t.round(3).to_string())
    t.round(4).to_csv(os.path.join(a.cikti, "bagimsiz_tuz_orani.csv"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("asama", choices=["dogrulama", "analiz", "test", "duzeltme", "bagimsiz"])
    p.add_argument("--veri", default=None, help="dogrulama ve test için zorunlu")
    p.add_argument("--cikti", default="sonuclar")
    p.add_argument("--tekrar", type=int, default=2, help="doğrulamada her örneğin tekrar sayısı")
    p.add_argument("--en_fazla", type=int, default=None, help="yalnızca deneme için: ilk N görüntü")
    p.add_argument("--kucult", type=int, default=None, help="yalnızca deneme için: görüntüyü N kat küçült")
    p.add_argument("--is_sayisi", type=int, default=None, help="paralel süreç sayısı (varsayılan: tüm çekirdekler)")
    a = p.parse_args()
    if a.asama not in ("analiz", "duzeltme") and not a.veri:
        p.error("--veri gerekli")
    {"dogrulama": dogrulama, "analiz": analiz, "test": test, "duzeltme": duzeltme,
     "bagimsiz": bagimsiz}[a.asama](a)


if __name__ == "__main__":
    main()

"""
Tahap 3 - Persamaan fitur & learning (UTS SIBC 2026)
Fitur: MAV, RMS, WL, ZC -> z-score -> regresi logistik (ditulis sendiri, gradient descent)

Pemakaian:
  python tahap3_learning.py rekam <subjek> <sesi>   # contoh: rekam budi 1
  python tahap3_learning.py latih                    # latih + validasi + bukti

Data disimpan di folder data_tahap3/ dengan nama <subjek>_s<sesi>.npz
Sesi 1 = pemasangan elektroda pertama; sesi 2 = elektroda DILEPAS lalu DIPASANG ULANG.
Minimal 2 subjek (anggota kelompok) x 2 sesi. Jangan pakai data kelompok lain.

Butuh: pip install numpy scipy matplotlib pyserial
File tahap2_filter.py harus satu folder (filter yang sama dipakai di sini).
"""
import sys, os, glob, json, time
import numpy as np
import scipy.signal as sg
import matplotlib.pyplot as plt
from tahap2_filter import rancang, F_LOW, F_HIGH, ORDER_BP, F_NOTCH, Q_NOTCH

PORT = "COM40"
BAUD = 115200
DIR = "data_tahap3"
# 4 blok x (5 s relaks + 5 s genggam) = 20 s relaks + 20 s genggam
JADWAL = [("RELAKS", 5), ("GENGGAM", 5)] * 4
CLS = {"RELAKS": 0, "GENGGAM": 1}
WIN_S, STEP_S = 0.2, 0.1      # jendela 200 ms, geser 100 ms
GUARD_S = 0.5                 # buang 0,5 s di awal tiap blok (waktu reaksi)
THR_ZC = 2.0                  # ambang ZC (satuan ADC setelah filter)
NAMA_FITUR = ["MAV", "RMS", "WL", "ZC"]


# ------------------------------------------------------------------ perekaman
def rekam(subjek, sesi):
    import serial
    os.makedirs(DIR, exist_ok=True)
    ser = serial.Serial(PORT, BAUD, timeout=1)
    ser.reset_input_buffer()
    print("Bersiap 3 detik ... ikuti perintah di layar.")
    time.sleep(3)
    ser.reset_input_buffer()
    x, t = [], []
    segs, t0 = [], time.time()
    start = 0.0
    for nama, dur in JADWAL:
        segs.append((start, start + dur, CLS[nama]))
        print(f">>> {nama} ({dur} s)")
        while time.time() - t0 < start + dur:
            s = ser.readline().decode(errors="ignore").strip()
            if s.isdigit():
                x.append(int(s))
                t.append(time.time() - t0)
        start += dur
    x, t = np.array(x, float), np.array(t)
    fs = len(x) / t[-1]
    path = os.path.join(DIR, f"{subjek}_s{sesi}.npz")
    np.savez(path, x=x, t=t, fs=fs, segs=np.array(segs))
    print(f"Selesai: {len(x)} sampel, fs = {fs:.0f} S/s -> {path}")


# ------------------------------------------------------------------ fitur
def fitur_jendela(w):
    """Persamaan fitur (ditulis sendiri, sesuai soal)."""
    w = np.asarray(w, float)
    d = np.diff(w)
    mav = np.mean(np.abs(w))                              # (1/N) sum |x[n]|
    rms = np.sqrt(np.mean(w ** 2))                        # sqrt((1/N) sum x[n]^2)
    wl = np.sum(np.abs(d))                                # sum |x[n]-x[n-1]|
    zc = np.sum((w[:-1] * w[1:] < 0) & (np.abs(d) > THR_ZC))  # zero crossing
    return [mav, rms, wl, zc]


def muat_berkas(path, id_berkas):
    d = np.load(path)
    x, t, fs, segs = d["x"], d["t"], float(d["fs"]), d["segs"]
    x = x - x.mean()
    sos_bp, sos_n, _, _ = rancang(fs)
    y = sg.sosfilt(np.vstack([sos_bp, sos_n]), x)        # kausal, sama dengan Tahap 2
    wn, st = int(WIN_S * fs), int(STEP_S * fs)
    X, lab, grp = [], [], []
    for i in range(0, len(y) - wn, st):
        ta, tb = t[i], t[i + wn - 1]
        for k, (s0, s1, c) in enumerate(segs):
            if ta >= s0 + GUARD_S and tb <= s1:
                X.append(fitur_jendela(y[i:i + wn]))
                lab.append(int(c))
                grp.append(id_berkas * 100 + k)
                break
    return np.array(X), np.array(lab), np.array(grp), fs


# ------------------------------------------------------------------ model
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def standarisasi(X):
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    return mu, sd


def latih_lr(Z, y, lam=1e-3, lr=0.5, n_iter=3000):
    """Regresi logistik: minimalkan cross-entropy + L2 dengan gradient descent."""
    w, b = np.zeros(Z.shape[1]), 0.0
    for _ in range(n_iter):
        g = sigmoid(Z @ w + b) - y                        # dL/dz
        w -= lr * (Z.T @ g / len(y) + lam * w)
        b -= lr * g.mean()
    return w, b


def cari_ambang(mav, y):
    """Pembanding: ambang tunggal MAV (dipilih agar akurasi latih maksimum)."""
    kand = np.unique(np.percentile(mav, np.linspace(1, 99, 99)))
    acc = [np.mean((mav > c).astype(int) == y) for c in kand]
    return float(kand[int(np.argmax(acc))])


def prediksi_lr(X, mu, sd, w, b):
    return (sigmoid(((X - mu) / sd) @ w + b) > 0.5).astype(int)


def conf(y, p):
    m = np.zeros((2, 2), int)
    for a, b_ in zip(y, p):
        m[a, b_] += 1
    return m


def cv_grup(X, y, g, k=5):
    """Cross-validation per BLOK (grup) supaya jendela yang tumpang tindih tidak bocor."""
    fold = {}
    for c in (0, 1):
        for i, gg in enumerate(sorted(set(g[y == c]))):
            fold[gg] = i % k
    f = np.array([fold[gg] for gg in g])
    P_lr, P_th = np.zeros_like(y), np.zeros_like(y)
    for j in range(k):
        tr, te = f != j, f == j
        if te.sum() == 0 or len(set(y[tr])) < 2:
            continue
        mu, sd = standarisasi(X[tr])
        w, b = latih_lr((X[tr] - mu) / sd, y[tr])
        P_lr[te] = prediksi_lr(X[te], mu, sd, w, b)
        P_th[te] = (X[te][:, 0] > cari_ambang(X[tr][:, 0], y[tr])).astype(int)
    return P_lr, P_th


def cetak_conf(nama, m):
    print(f"  {nama}:  (baris = sebenarnya, kolom = prediksi)")
    print("            relaks  genggam")
    print(f"   relaks   {m[0,0]:6d}  {m[0,1]:6d}")
    print(f"   genggam  {m[1,0]:6d}  {m[1,1]:6d}")


# ------------------------------------------------------------------ latih
def latih():
    files = sorted(glob.glob(os.path.join(DIR, "*_s*.npz")))
    if not files:
        print(f"Tidak ada data di {DIR}/. Jalankan 'rekam' dulu.")
        return
    data = {1: [], 2: []}
    fs_list = []
    for i, p in enumerate(files):
        sesi = int(os.path.basename(p).split("_s")[-1].split(".")[0])
        X, y, g, fs = muat_berkas(p, i)
        fs_list.append(fs)
        data.setdefault(sesi, []).append((X, y, g))
        print(f"{os.path.basename(p)}: {len(y)} jendela (relaks={np.sum(y==0)}, genggam={np.sum(y==1)})")
    cat = lambda L: tuple(np.concatenate([a[i] for a in L]) for i in range(3))
    if not data[1]:
        print("Butuh data sesi 1."); return
    X1, y1, g1 = cat(data[1])

    # --- cross-validation pada sesi 1 ---
    P_lr, P_th = cv_grup(X1, y1, g1)
    print("\n=== Cross-validation (sesi 1, per blok) ===")
    print(f"Akurasi regresi logistik : {np.mean(P_lr == y1)*100:.1f} %")
    print(f"Akurasi ambang tunggal MAV: {np.mean(P_th == y1)*100:.1f} %")
    cetak_conf("Confusion matrix regresi logistik (CV)", conf(y1, P_lr))

    # --- model akhir pada seluruh sesi 1 ---
    mu, sd = standarisasi(X1)
    w, b = latih_lr((X1 - mu) / sd, y1)
    thr = cari_ambang(X1[:, 0], y1)
    print("\n=== Persamaan keputusan hasil latih ===")
    print("z = b0 + " + " + ".join(f"w{i+1}*({n}-mu{i+1})/s{i+1}" for i, n in enumerate(NAMA_FITUR)))
    print("P(grip) = 1 / (1 + exp(-z))")
    print(f"b0 = {b:+.4f}")
    print("| Fitur |   mu   |  sigma |    w   |")
    for i, n in enumerate(NAMA_FITUR):
        print(f"| {n:4s}  | {mu[i]:6.2f} | {sd[i]:6.2f} | {w[i]:+.3f} |")
    print(f"Ambang tunggal MAV (pembanding): {thr:.2f}")

    # --- sesi 2 (elektroda dipasang ulang) ---
    sesi2_ok = bool(data.get(2))
    if sesi2_ok:
        X2, y2, g2 = cat(data[2])
        p2 = prediksi_lr(X2, mu, sd, w, b)
        p2t = (X2[:, 0] > thr).astype(int)
        print("\n=== Validasi jujur: latih sesi 1, uji sesi 2 ===")
        print(f"Akurasi regresi logistik : {np.mean(p2 == y2)*100:.1f} %")
        print(f"Akurasi ambang tunggal MAV: {np.mean(p2t == y2)*100:.1f} %")
        cetak_conf("Confusion matrix regresi logistik (sesi 2)", conf(y2, p2))
    else:
        print("\n(Belum ada data sesi 2: lepas, pasang ulang elektroda, lalu rekam sesi 2.)")

    # --- sebaran fitur ---
    fig, ax = plt.subplots(1, 4, figsize=(13, 3))
    sets = [(X1, y1, "sesi 1", "-")]
    if sesi2_ok:
        sets.append((X2, y2, "sesi 2", "--"))
    for j, n in enumerate(NAMA_FITUR):
        for X, y, nm, ls in sets:
            for c, warna in ((0, "#4C78A8"), (1, "#F58518")):
                ax[j].hist(X[y == c, j], bins=30, histtype="step", color=warna, ls=ls,
                           label=f"{'relaks' if c == 0 else 'genggam'} {nm}")
        ax[j].set_title(n)
    ax[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig("tahap3_fitur.png", dpi=150)

    # --- simpan model untuk Tahap 4 ---
    model = {"fs": float(np.mean(fs_list)), "win_s": WIN_S, "thr_zc": THR_ZC,
             "fitur": NAMA_FITUR, "mu": mu.tolist(), "sigma": sd.tolist(),
             "w": w.tolist(), "b": float(b),
             "filter": {"F_LOW": F_LOW, "F_HIGH": F_HIGH, "ORDER_BP": ORDER_BP,
                        "F_NOTCH": F_NOTCH, "Q_NOTCH": Q_NOTCH}}
    with open("model_tahap3.json", "w") as f:
        json.dump(model, f, indent=2)
    print("\nTersimpan: model_tahap3.json, tahap3_fitur.png")
    plt.show()


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "rekam" and len(a) >= 3:
        rekam(a[1], a[2])
    else:
        latih()

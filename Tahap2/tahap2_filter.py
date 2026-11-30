"""
Tahap 2 - Filter digital (UTS SIBC 2026)
Rantai filter KAUSAL: band-pass 20-400 Hz -> notch 50 Hz -> (rectify) -> low-pass (envelope)

Pemakaian:
  python tahap2_filter.py rekam      # rekam 10 s: relaks 3 s, genggam 4 s, relaks 3 s
  python tahap2_filter.py analisis   # hitung filter, Bode, spektrum, tabel bukti

Butuh: pip install numpy scipy matplotlib pyserial
(.ino dari Tahap 1 dipakai apa adanya.)
"""
import sys, time
import numpy as np
import scipy.signal as sg
import matplotlib.pyplot as plt

PORT = "COM40"          # <-- sama seperti Tahap 1
BAUD = 115200
FILE = "emg_tahap2.npz"
FASE = [(0, 3, "RELAKS"), (3, 7, "GENGGAM KUAT"), (7, 10, "RELAKS")]
TOTAL_S = 10

# ---- parameter filter (ubah di sini, jelaskan alasannya di laporan) ----
F_LOW, F_HIGH = 20.0, 400.0   # band-pass (Hz); F_HIGH dibatasi < Nyquist
ORDER_BP = 4                  # orde Butterworth band-pass
F_NOTCH, Q_NOTCH = 50.0, 10.0 # notch jaringan listrik PLN
F_ENV, ORDER_ENV = 15.0, 2    # low-pass envelope


def rekam():
    import serial
    ser = serial.Serial(PORT, BAUD, timeout=1)
    ser.reset_input_buffer()
    x, t0, fase_now = [], time.time(), None
    print("Mulai dalam 2 detik ...")
    time.sleep(2)
    ser.reset_input_buffer()
    t0 = time.time()
    while time.time() - t0 < TOTAL_S:
        t = time.time() - t0
        for a, b, nama in FASE:
            if a <= t < b and nama + str(a) != fase_now:
                fase_now = nama + str(a)
                print(f">>> {nama}  ({a}-{b} s)")
        s = ser.readline().decode(errors="ignore").strip()
        if s.isdigit():
            x.append(int(s))
    x = np.array(x, float)
    fs = len(x) / (time.time() - t0)
    np.savez(FILE, x=x, fs=fs)
    print(f"Selesai. {len(x)} sampel, fs = {fs:.0f} S/s -> {FILE}")


def rancang(fs):
    hi = min(F_HIGH, 0.8 * fs / 2)
    sos_bp = sg.butter(ORDER_BP, [F_LOW, hi], btype="bandpass", fs=fs, output="sos")
    b, a = sg.iirnotch(F_NOTCH, Q_NOTCH, fs=fs)
    sos_n = sg.tf2sos(b, a)
    sos_env = sg.butter(ORDER_ENV, F_ENV, btype="lowpass", fs=fs, output="sos")
    return sos_bp, sos_n, sos_env, hi


def rms(x):
    x = np.asarray(x, float)
    return float(np.sqrt(np.mean(x ** 2)))


def band_power(f, P, f0, bw=1.0):
    m = (f >= f0 - bw) & (f <= f0 + bw)
    return float(np.sum(P[m]) * (f[1] - f[0]))


def analisis():
    d = np.load(FILE)
    x, fs = d["x"], float(d["fs"])
    x = x - x.mean()
    sos_bp, sos_n, sos_env, hi = rancang(fs)
    sos_emg = np.vstack([sos_bp, sos_n])

    # --- filter kausal (sosfilt, satu arah, seperti real-time) ---
    y = sg.sosfilt(sos_emg, x)
    env = sg.sosfilt(sos_env, np.abs(y))

    # buang transien awal 0,5 s
    n0 = int(0.5 * fs)
    t = np.arange(len(x)) / fs

    # --- Bode ---
    f, h = sg.sosfreqz(sos_emg, worN=8192, fs=fs)
    mag = 20 * np.log10(np.maximum(np.abs(h), 1e-12))
    ph = np.unwrap(np.angle(h))
    gd = -np.gradient(ph, 2 * np.pi * f)          # detik
    fe, he = sg.sosfreqz(sos_env, worN=8192, fs=fs)
    phe = np.unwrap(np.angle(he))
    gde = -np.gradient(phe, 2 * np.pi * fe)
    m_pass = (f >= 60) & (f <= hi)                # di luar sekitar notch
    gd_chain = float(np.max(gd[m_pass]) * 1000)
    gd_env = float(gde[1] * 1000)                 # ~0 Hz
    mag50 = float(mag[np.argmin(np.abs(f - F_NOTCH))])

    fig1, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    ax[0].semilogx(f[1:], mag[1:])
    ax[0].set_ylabel("Magnitudo (dB)")
    ax[0].set_ylim(-80, 5)
    ax[0].grid(True, which="both", alpha=0.3)
    ax[0].set_title("Bode rantai filter (band-pass + notch 50 Hz)")
    ax[1].semilogx(f[1:], gd[1:] * 1000)
    ax[1].set_ylabel("Delay grup (ms)")
    ax[1].set_xlabel("Frekuensi (Hz)")
    ax[1].set_ylim(0, 40)
    ax[1].grid(True, which="both", alpha=0.3)
    fig1.tight_layout()
    fig1.savefig("tahap2_bode.png", dpi=150)

    # --- plot waktu ---
    fig2, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    for a, ttl, sig in zip(ax, ["Mentah (offset dihapus)", "Terfilter (BP + notch)",
                                "Envelope (|y| lalu low-pass)"], [x, y, env]):
        a.plot(t, sig, lw=0.6)
        a.set_ylabel("ADC")
        a.set_title(ttl, fontsize=10)
        for (s, e, nama) in FASE:
            if "GENGGAM" in nama:
                a.axvspan(s, e, color="orange", alpha=0.12)
    ax[-1].set_xlabel("Waktu (s)")
    fig2.tight_layout()
    fig2.savefig("tahap2_waktu.png", dpi=150)

    # --- spektrum Welch sebelum/sesudah ---
    fw, Pb = sg.welch(x[n0:], fs, nperseg=1024)
    _, Pa = sg.welch(y[n0:], fs, nperseg=1024)
    att50 = 10 * np.log10(band_power(fw, Pb, F_NOTCH) / band_power(fw, Pa, F_NOTCH))
    fig3, ax = plt.subplots(figsize=(9, 4))
    ax.semilogy(fw, Pb, label="sebelum filter")
    ax.semilogy(fw, Pa, label="sesudah filter")
    ax.axvline(F_NOTCH, color="r", ls="--", lw=0.8)
    ax.set_xlabel("Frekuensi (Hz)")
    ax.set_ylabel("PSD (Welch)")
    ax.set_title("Spektrum sebelum vs sesudah")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig3.tight_layout()
    fig3.savefig("tahap2_spektrum.png", dpi=150)

    # --- tabel bukti ---
    rel = ((t >= 0.5) & (t < 2.8)) | ((t >= 7.3))
    gen = (t >= 3.5) & (t < 6.7)
    print(f"\nfs = {fs:.0f} S/s | band-pass {F_LOW:.0f}-{hi:.0f} Hz orde {ORDER_BP} | "
          f"notch {F_NOTCH:.0f} Hz Q={Q_NOTCH:.0f} | envelope LPF {F_ENV:.0f} Hz orde {ORDER_ENV}")
    print("\n| Ukuran | Nilai | Target |")
    print("|---|---|---|")
    print(f"| Komponen 50 Hz turun (Welch) | {att50:.1f} dB | >= 20 dB |")
    print(f"| Gain filter di 50 Hz (Bode) | {mag50:.1f} dB | - |")
    print(f"| Delay grup maks. rantai (60-{hi:.0f} Hz) | {gd_chain:.1f} ms | < 20 ms |")
    print(f"| Delay envelope LPF (~0 Hz) | {gd_env:.1f} ms | - |")
    print(f"| Delay total jalur envelope | {gd_chain + gd_env:.1f} ms | - |")
    print(f"| RMS mentah relaks / genggam | {rms(x[rel]):.1f} / {rms(x[gen]):.1f} | rasio {rms(x[gen])/rms(x[rel]):.1f}x |")
    print(f"| RMS terfilter relaks / genggam | {rms(y[rel]):.1f} / {rms(y[gen]):.1f} | rasio {rms(y[gen])/rms(y[rel]):.1f}x |")
    print(f"| Envelope min/rata-rata saat genggam | {env[gen].min():.1f} / {env[gen].mean():.1f} | min tidak mendekati 0 |")
    print("\nTersimpan: tahap2_bode.png, tahap2_waktu.png, tahap2_spektrum.png")
    plt.show()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "rekam":
        rekam()
    else:
        analisis()

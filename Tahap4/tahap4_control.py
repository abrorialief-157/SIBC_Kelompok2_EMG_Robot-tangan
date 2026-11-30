"""
Tahap 4 - Keputusan real-time -> servo (UTS SIBC 2026)

EMG (Arduino, 1 kHz) -> filter kausal (BP + notch) -> fitur MAV/RMS/WL/ZC
-> persamaan regresi logistik (numpy) -> histeresis + voting -> kirim S45 / S70 ke Arduino.

Pemakaian:
  python tahap4_control.py kalibrasi     # ambang fallback Arduino (relaks 4 s, genggam 4 s)
  python tahap4_control.py jalan         # kontrol real-time, Ctrl+C untuk berhenti
  python tahap4_control.py jalan 120     # uji 120 detik (untuk hitung gerakan salah)
  python tahap4_control.py analisis      # latensi (median, p95) dari kontrol_log.csv

Prasyarat: model_tahap3.json (hasil Tahap 3) di folder yang sama, sketch tahap4_servo.ino
sudah di-upload. Butuh: pip install numpy scipy pyserial
"""
import sys, time, json, csv, collections
import numpy as np
import scipy.signal as sg
import serial

PORT = "COM5"
BAUD = 115200
MODEL = "model_tahap3.json"
KAL = "kalibrasi_fallback.json"
LOG = "kontrol_log.csv"

STEP_S = 0.05                 # keputusan tiap 50 ms
P_ON, P_OFF = 0.6, 0.4        # histeresis: genggam jika P > 0,6 ; relaks jika P < 0,4
VOTE_ON, VOTE_OFF = 2, 4      # voting: berapa keputusan berturut-turut sebelum pindah keadaan
ANGLE_OPEN, ANGLE_GRIP = 45, 70
HEARTBEAT_S = 0.1             # kirim ulang sudut aktif (tanda PC masih hidup)

# envelope lokal untuk fallback - HARUS sama dengan sketch Arduino
NB = (0.98453371, -1.87269440, 0.98453371)
NA1, NA2 = -1.87269440, 0.96906742
DC_ALPHA, ENV_ALPHA = 0.01, 0.02


# ------------------------------------------------------------------ umum
def buka_serial():
    ser = serial.Serial(PORT, BAUD, timeout=0.01)
    print("Membuka port, menunggu Arduino siap (2 s) ...")
    time.sleep(2)                       # Arduino reset saat port dibuka
    ser.reset_input_buffer()
    return ser


class Aliran:
    """Membaca baris angka dari serial; mengembalikan (daftar_angka, waktu_terima)."""
    def __init__(self, ser):
        self.ser, self.rx = ser, b""

    def baca(self):
        n = self.ser.in_waiting
        d = self.ser.read(n if n else 1)
        t = time.perf_counter()
        self.rx += d
        parts = self.rx.split(b"\n")
        self.rx = parts[-1]
        out = []
        for q in parts[:-1]:
            q = q.strip()
            if q.isdigit():
                out.append(int(q))
        return out, t


def baca_detik(al, detik):
    x, t0 = [], time.perf_counter()
    while time.perf_counter() - t0 < detik:
        v, _ = al.baca()
        x += v
    return np.array(x, float)


def muat_model():
    m = json.load(open(MODEL))
    for k in ("mu", "sigma", "w"):
        m[k] = np.array(m[k], float)
    return m


def rancang_sos(m):
    f, fs = m["filter"], m["fs"]
    hi = min(f["F_HIGH"], 0.8 * fs / 2)
    bp = sg.butter(f["ORDER_BP"], [f["F_LOW"], hi], btype="bandpass", fs=fs, output="sos")
    b, a = sg.iirnotch(f["F_NOTCH"], f["Q_NOTCH"], fs=fs)
    return np.vstack([bp, sg.tf2sos(b, a)])


def fitur(w, thr_zc):
    """Persamaan fitur - sama dengan Tahap 3."""
    d = np.diff(w)
    mav = np.mean(np.abs(w))
    rms = np.sqrt(np.mean(w ** 2))
    wl = np.sum(np.abs(d))
    zc = np.sum((w[:-1] * w[1:] < 0) & (np.abs(d) > thr_zc))
    return np.array([mav, rms, wl, zc], float)


def env_lokal(x):
    """Tiruan persis envelope lokal di Arduino (DC dibuang -> notch -> |x| -> low-pass)."""
    dc, env = 512.0, 0.0
    x1 = x2 = y1 = y2 = 0.0
    out = np.empty(len(x))
    for i, v in enumerate(x):
        dc += (v - dc) * DC_ALPHA
        xd = v - dc
        yn = NB[0] * xd + NB[1] * x1 + NB[2] * x2 - NA1 * y1 - NA2 * y2
        x2, x1, y2, y1 = x1, xd, y1, yn
        env += (abs(yn) - env) * ENV_ALPHA
        out[i] = env
    return out


# ------------------------------------------------------------------ kalibrasi fallback
def kalibrasi():
    ser = buka_serial()
    al = Aliran(ser)
    print(">>> RELAKS 4 detik")
    xr = baca_detik(al, 4)
    print(">>> GENGGAM KUAT 4 detik")
    xg = baca_detik(al, 4)
    env = env_lokal(np.concatenate([xr, xg]))
    nr = len(xr)
    base = float(np.median(env[1000:nr]))
    peak = float(np.median(env[nr + 800:]))
    on = base + 0.6 * (peak - base)
    off = base + 0.4 * (peak - base)
    print(f"Envelope lokal: relaks = {base:.1f}, genggam = {peak:.1f}  (rasio {peak/max(base,1e-9):.1f}x)")
    if peak < 2 * base:
        print("PERINGATAN: pemisahan kecil. Genggam lebih kuat atau ulangi kalibrasi.")
    print(f"Ambang fallback: ON = {on:.1f}, OFF = {off:.1f}")
    ser.write(f"T{on:.1f},{off:.1f}\n".encode())
    json.dump({"base": base, "peak": peak, "on": on, "off": off}, open(KAL, "w"), indent=2)
    time.sleep(0.2)
    ser.close()
    print(f"Terkirim ke Arduino (disimpan di EEPROM) dan ke {KAL}.")


# ------------------------------------------------------------------ kontrol real-time
def jalan(durasi=None):
    m = muat_model()
    fs = m["fs"]
    wn = int(round(m["win_s"] * fs))
    step = int(round(STEP_S * fs))
    mu, sd, w, b0, thr_zc = m["mu"], m["sigma"], m["w"], m["b"], m["thr_zc"]
    sos = rancang_sos(m)

    ser = buka_serial()
    al = Aliran(ser)

    # --- kalibrasi awal: DC dan derau saat relaks (1,5 s) ---
    print("Relaks selama 1,5 detik untuk kalibrasi awal ...")
    x0 = baca_detik(al, 1.5)
    if len(x0) < 500:
        print("Data tidak masuk. Cek PORT, baud, dan sketch tahap4_servo.ino.")
        ser.close(); return
    dc = float(np.mean(x0[200:]))
    zi = np.zeros((sos.shape[0], 2))
    y0, zi = sg.sosfilt(sos, x0 - dc, zi=zi)
    s20 = np.convolve(np.abs(y0), np.ones(20) / 20, mode="valid")[300:]
    base_mean, base_std = float(np.mean(s20)), float(np.std(s20))
    onset_thr = max(3 * base_mean, base_mean + 6 * base_std)
    rearm_thr = max(1.5 * base_mean, base_mean + 2 * base_std)
    print(f"Derau dasar = {base_mean:.1f} ; ambang onset kontraksi = {onset_thr:.1f}")

    buf = np.zeros(wn)
    tail = y0[-wn:]
    buf[-len(tail):] = tail

    state, votes = 0, collections.deque(maxlen=max(VOTE_ON, VOTE_OFF))
    armed, below_since = True, None
    pend_onset = ""
    n_s70, count = 0, 0
    t_start = time.perf_counter()
    last_hb, last_print = 0.0, 0.0
    ser.write(f"S{ANGLE_OPEN}\n".encode())

    f = open(LOG, "w", newline="")
    wr = csv.writer(f)
    wr.writerow(["t_s", "P", "vote", "state", "cmd", "onset_t", "env20"])
    print("Mulai kontrol. Tekan Ctrl+C untuk berhenti.\n")
    try:
        while True:
            vals, t_now = al.baca()
            if vals:
                ys, zi = sg.sosfilt(sos, np.array(vals, float) - dc, zi=zi)
                buf = np.concatenate([buf, ys])[-wn:]
                count += len(vals)
            t_rel = t_now - t_start
            if durasi and t_rel >= durasi:
                break

            # --- deteksi onset kontraksi (untuk pengukuran latensi) ---
            e20 = float(np.mean(np.abs(buf[-20:])))
            if armed and e20 > onset_thr:
                pend_onset = f"{t_rel:.4f}"
                armed = False
            elif not armed:
                if e20 < rearm_thr:
                    below_since = below_since or t_now
                    if t_now - below_since > 0.5:
                        armed, below_since = True, None
                else:
                    below_since = None

            # --- keputusan tiap 50 ms ---
            if count >= step:
                count -= step
                z = b0 + np.sum(w * (fitur(buf, thr_zc) - mu) / sd)       # persamaan z
                P = 1.0 / (1.0 + np.exp(-z))                                 # P(grip)
                v = 1 if P > P_ON else (-1 if P < P_OFF else 0)             # histeresis
                votes.append(v)
                vl = list(votes)
                cmd = ""
                if state == 0 and len(vl) >= VOTE_ON and all(q == 1 for q in vl[-VOTE_ON:]):
                    state, cmd = 1, ANGLE_GRIP; n_s70 += 1                    # voting -> genggam
                elif state == 1 and len(vl) >= VOTE_OFF and all(q == -1 for q in vl[-VOTE_OFF:]):
                    state, cmd = 0, ANGLE_OPEN                                # voting -> relaks
                if cmd:
                    ser.write(f"S{cmd}\n".encode())
                    last_hb = t_now
                wr.writerow([f"{t_rel:.4f}", f"{P:.3f}", v, state, cmd, pend_onset, f"{e20:.1f}"])
                pend_onset = ""

            # --- detak jantung: kirim ulang sudut aktif ---
            if t_now - last_hb > HEARTBEAT_S:
                ser.write(f"S{ANGLE_GRIP if state else ANGLE_OPEN}\n".encode())
                last_hb = t_now
            if t_now - last_print > 0.25:
                print(f"\rt={t_rel:6.1f} s  state={'GENGGAM' if state else 'RELAKS ':7s}  env={e20:6.1f}", end="")
                last_print = t_now
    except KeyboardInterrupt:
        pass
    f.close()
    print(f"\n\nSelesai. Perintah S{ANGLE_GRIP} (genggam) terkirim: {n_s70} kali. Log: {LOG}")
    if durasi:
        print(f"Jika selama {durasi} s tidak ada genggam sengaja, itu = {n_s70} gerakan salah.")
    ser.close()


# ------------------------------------------------------------------ analisis latensi
def analisis():
    """Latensi = dari awal kenaikan envelope (onset) sampai perintah S70 terkirim.
    Onset dicari mundur dari tiap S70 pada kolom env20 (tidak bergantung deteksi saat jalan)."""
    rows = list(csv.DictReader(open(LOG)))
    t = np.array([float(r["t_s"]) for r in rows])
    env = np.array([float(r["env20"]) for r in rows])
    st = np.array([int(r["state"]) for r in rows])
    c70 = [float(r["t_s"]) for r in rows if r["cmd"] == str(ANGLE_GRIP)]
    c45 = [float(r["t_s"]) for r in rows if r["cmd"] == str(ANGLE_OPEN)]
    base = float(np.median(env[st == 0])) if np.any(st == 0) else float(np.median(env))
    thr = max(3 * base, base + 4)
    lat = []
    for ts in c70:
        j = min(int(np.searchsorted(t, ts)), len(t) - 1)
        while j > 0 and env[j - 1] > thr:
            j -= 1
        lat.append(ts - t[j])
    print(f"Durasi log        : {t[-1]:.1f} s")
    print(f"Perintah S{ANGLE_GRIP} (genggam): {len(c70)}   S{ANGLE_OPEN} (buka): {len(c45)}")
    print(f"Derau dasar (env relaks) = {base:.1f} ; ambang onset = {thr:.1f}")
    if lat:
        lat_ms = np.array(lat) * 1000
        print("\n| Ukuran | Nilai | Target |\n|---|---|---|")
        print(f"| Jumlah kontraksi dianalisis | {len(lat)} | 20 |")
        print(f"| Latensi median (onset -> perintah) | {np.median(lat_ms):.0f} ms | - |")
        print(f"| Latensi p95 | {np.percentile(lat_ms, 95):.0f} ms | < 400 ms |")
        print("\nTambahkan waktu gerak servo (dari video) untuk latensi total jari.")
        if len(lat) < 20:
            print("Catatan: kurang dari 20 kontraksi, p95 belum representatif.")
    else:
        print("Tidak ada perintah S70 pada log.")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "kalibrasi":
        kalibrasi()
    elif a and a[0] == "jalan":
        jalan(float(a[1]) if len(a) > 1 else None)
    elif a and a[0] == "analisis":
        analisis()
    else:
        print(__doc__)

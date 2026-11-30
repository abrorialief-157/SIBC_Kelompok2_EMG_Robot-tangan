"""
Tahap 1 - Baca sinyal EMG real-time (UTS SIBC 2026)
Menampilkan 3 detik terakhir sinyal EMG, offset dihapus otomatis, skala otomatis.

Tombol (klik jendela plot dulu):
  r : rekam 5 detik RELAKS
  g : rekam 5 detik GENGGAM
  s : simpan screenshot (tahap1_screenshot.png)
Setelah r dan g selesai, tabel RMS relaks vs genggam dicetak di terminal.

pip install pyserial numpy matplotlib
"""
import threading, time, collections
import numpy as np
import serial
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

PORT = "COM40"        # <-- ganti (Linux/Mac: /dev/ttyUSB0 atau /dev/ttyACM0)
BAUD = 115200
FS_NOMINAL = 1000    # Hz, harus sama dengan di .ino
WINDOW_S = 3
REC_S = 5
ADC_MAX = 1023

buf = collections.deque(maxlen=FS_NOMINAL * WINDOW_S)
lock = threading.Lock()
rec = {"mode": None, "t0": 0, "data": []}
results = {}
count_total = 0
t_start = time.time()
sat_count = 0


def reader():
    global count_total, sat_count
    ser = serial.Serial(PORT, BAUD, timeout=1)
    ser.reset_input_buffer()
    while True:
        line = ser.readline().decode(errors="ignore").strip()
        if not line.isdigit():
            continue
        v = int(line)
        with lock:
            buf.append(v)
            count_total += 1
            if v <= 0 or v >= ADC_MAX:
                sat_count += 1
            if rec["mode"]:
                rec["data"].append(v)


threading.Thread(target=reader, daemon=True).start()

fig, ax = plt.subplots(figsize=(10, 4))
(line,) = ax.plot([], [], lw=0.8)
txt = ax.text(0.01, 0.95, "", transform=ax.transAxes, va="top", family="monospace")
ax.set_xlabel("Waktu (s)")
ax.set_ylabel("EMG (ADC, offset dihapus)")
ax.set_title("EMG real-time - 3 detik terakhir")


def rms(x):
    x = np.asarray(x, float)
    x = x - x.mean()
    return float(np.sqrt(np.mean(x ** 2)))


def update(_):
    with lock:
        y = np.array(buf, float)
        n = count_total
        sat = sat_count
        mode = rec["mode"]
        if mode and time.time() - rec["t0"] >= REC_S:
            results[mode] = rms(rec["data"])
            print(f"[{mode}] RMS = {results[mode]:.2f} ({len(rec['data'])} sampel)")
            rec["mode"], rec["data"] = None, []
            mode = None
            if "relaks" in results and "genggam" in results:
                r = results["genggam"] / results["relaks"]
                print("\n| Kondisi | RMS |\n|---|---|")
                print(f"| Relaks | {results['relaks']:.2f} |")
                print(f"| Genggam | {results['genggam']:.2f} |")
                print(f"Rasio genggam/relaks = {r:.1f}x (target >= 5x)\n")
    if len(y) < 10:
        return (line,)
    y = y - y.mean()                       # hapus offset DC
    t = np.arange(len(y)) / FS_NOMINAL - len(y) / FS_NOMINAL
    line.set_data(t, y)
    ax.set_xlim(-WINDOW_S, 0)
    m = max(10, np.max(np.abs(y)) * 1.2)   # skala otomatis
    ax.set_ylim(-m, m)
    fs = n / (time.time() - t_start)
    status = f"fs={fs:6.0f} S/s  saturasi={sat}  RMS={rms(y):.1f}"
    if mode:
        status += f"  REKAM {mode} {REC_S - (time.time() - rec['t0']):.1f}s"
    txt.set_text(status)
    return (line,)


def on_key(e):
    with lock:
        if e.key == "r":
            rec.update(mode="relaks", t0=time.time(), data=[])
            print("Rekam RELAKS 5 s ...")
        elif e.key == "g":
            rec.update(mode="genggam", t0=time.time(), data=[])
            print("Rekam GENGGAM 5 s ...")
    if e.key == "s":
        fig.savefig("tahap1_screenshot.png", dpi=150)
        print("Tersimpan: tahap1_screenshot.png")


fig.canvas.mpl_connect("key_press_event", on_key)
ani = FuncAnimation(fig, update, interval=50, blit=False, cache_frame_data=False)
plt.tight_layout()
plt.show()

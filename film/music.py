#!/usr/bin/env python3
"""The soundtrack, synthesised here (no samples, no third-party music): slow pads, a soft low pulse and a few bell notes. Usage: music.py SECONDS OUT.wav"""
import sys
import wave

import numpy as np

SR = 48000
T = float(sys.argv[1])
n = int(T * SR)
t = np.arange(n) / SR
rng = np.random.default_rng(7)
hz = lambda m: 440 * 2 ** ((m - 69) / 12)
BAR = 7.5
CHORDS = [(38, 57, 62, 64, 69), (34, 58, 62, 65, 69), (41, 57, 60, 64, 67), (36, 55, 60, 62, 67)]  # Dm9, Bbmaj7, Fmaj7, Csus2
L, R = np.zeros(n), np.zeros(n)


def add(sig, start, pan=0.0, gain=1.0):
    i = int(start * SR)
    if i >= n:
        return
    sig = sig[:n - i] * gain
    L[i:i + len(sig)] += sig * np.cos((pan + 1) * np.pi / 4)
    R[i:i + len(sig)] += sig * np.sin((pan + 1) * np.pi / 4)


for b in range(int(np.ceil(T / BAR))):
    d = BAR + 3.5
    x = np.arange(int(d * SR)) / SR
    env = np.clip(x / 3.0, 0, 1) ** 1.5 * np.clip((d - x) / 3.5, 0, 1) ** 1.5
    for k, m in enumerate(CHORDS[b % 4]):
        for det, pan in ((-0.05, -0.7), (0.05, 0.7)):
            f, ph = hz(m + det), rng.uniform(0, 6.28, 6)
            s = sum(np.sin(2 * np.pi * f * h * x + ph[h - 1]) * 0.55 ** h * (1 + 0.25 * np.sin(2 * np.pi * 0.07 * h * x + ph[h - 1])) for h in range(1, 6))
            add(s * env, b * BAR, pan, 0.055 if k else 0.11)
    for j, m in enumerate((74, 81, 76, 86)[: 4 if b % 2 else 2]):  # bells
        y = np.arange(int(4.5 * SR)) / SR
        f = hz(m)
        s = (np.sin(2 * np.pi * f * y) + 0.35 * np.sin(2 * np.pi * 2.76 * f * y) * np.exp(-3 * y)) * np.exp(-1.1 * y) * np.clip(y / 0.008, 0, 1)
        if b:
            add(s, b * BAR + 1.875 * j + 0.05, (-0.4, 0.4, -0.15, 0.25)[j], 0.045)
    if 1 <= b < T / BAR - 2:  # soft pulse
        for q in range(4):
            y = np.arange(int(1.2 * SR)) / SR
            add(np.sin(2 * np.pi * (46 * y + 9 * (1 - np.exp(-18 * y)) / 6)) * np.exp(-5 * y) * np.clip(y / 0.006, 0, 1), b * BAR + q * BAR / 4, 0, 0.16)
wet = np.exp(-np.arange(int(2.8 * SR)) / SR * 2.4)  # reverberation: decaying noise
N = 1 << int(np.ceil(np.log2(n + len(wet))))
out = []
for ch in (L, R):
    ir = rng.normal(size=len(wet)) * wet
    ir = np.convolve(ir, np.ones(24) / 24, "same")
    ir /= np.sqrt((ir ** 2).sum())
    out.append(ch + 0.5 * np.fft.irfft(np.fft.rfft(ch, N) * np.fft.rfft(ir, N), N)[:n])
y = np.stack(out, 1)
y *= (np.clip(t / 2.5, 0, 1) * np.clip((T - t) / 5, 0, 1))[:, None]
y = np.tanh(y / np.abs(y).max() * 1.1) * 0.7
with wave.open(sys.argv[2], "wb") as w:
    w.setnchannels(2), w.setsampwidth(2), w.setframerate(SR)
    w.writeframes((y * 32767).astype("<i2").tobytes())
print("peak", np.abs(y).max().round(3), "rms", np.sqrt((y ** 2).mean()).round(3))

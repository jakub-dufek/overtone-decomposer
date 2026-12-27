import matplotlib.pyplot as plt
import numpy as np


def plot_mag(frqs, X):
    plt.xlim(0, 4000)
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Magnitude [-]")
    plt.plot(frqs, X)
    return


def plot_log(frqs, X):
    plt.xlim(0, 4000)
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Magnitude [dB]")
    plt.plot(frqs, X)
    return

def plot_ceps(X_ceps, Fs):
    time_axis = np.arange(len(X_ceps)) / Fs

    plt.plot(time_axis * 1000, X_ceps) # osa x v milisekundách
    plt.axvspan(3, 9, color='green', alpha=0.15, label='Monk voice range (3-9 ms = A2-E4)')
    plt.xlabel("Quefrency [ms]")
    plt.ylabel("Amplitude [-]")
    plt.xlim(0, 17)
    plt.ylim(-1, 1)
    plt.legend()
    plt.show()
    return


def plot_before_after(x, x_clean, Fs):
      # Spectrograms (original vs sanitized)
    chunk_size = int(0.1*Fs)
    plt.figure(figsize=(12, 6))

    plt.subplot(2, 1, 1)
    plt.specgram(x, Fs=Fs, NFFT=chunk_size, noverlap=chunk_size // 2)
    plt.ylim(0, 2500)
    plt.title("Original signal")
    plt.ylabel("Frequency [Hz]")

    plt.subplot(2, 1, 2)
    plt.specgram(x_clean, Fs=Fs, NFFT=chunk_size, noverlap=chunk_size // 2)
    plt.ylim(0, 2500)
    plt.title("Sanitized signal")
    plt.xlabel("Time [s]")
    plt.ylabel("Frequency [Hz]")

    plt.tight_layout()
    plt.show()
    return

import matplotlib.pyplot as plt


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

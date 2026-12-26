import numpy as np
from scipy.signal.windows import tukey
from scipy.io import wavfile


def apply_hanning(x):
    w = np.hanning(len(x))
    return x*w


def calc_log_spec(x_chunk):
    X_fft = np.fft.rfft(x_chunk)
    absX = np.abs(X_fft)
    absX = absX / np.max(absX)
    return 20*np.log10(absX + 1e-12)


  # Zeropadding
def pad_zero(x, z_coef):
    x_zpad = np.zeros(z_coef * len(x))
    x_zpad[:len(x)] = x
    return x_zpad


# f0 estimate
def estim_f0(log_spec, Fs):
    ceps_v = np.fft.irfft(log_spec)       # IFT
    ceps_v[:int(0.003*Fs)] = -np.inf      # mask
    ceps_v[int(0.009*Fs):] = -np.inf      # mask
    return Fs / np.argmax(ceps_v)


# f0 exact calculation
def narrowdown_freq(frqs, log_spec, fk, f0_radius):
    freq_mask = (fk-f0_radius <= frqs) & (frqs <= fk+f0_radius)   # giant bool vector
    harm_frqs_s = frqs[freq_mask]                                 # Apply mask
    harm_amps_s = log_spec[freq_mask]                             # Apply mask

    if harm_amps_s.size == 0:                                     # if neighbouring harmonic out of bounds, ignore
      return float(fk), -np.inf

    max_i = np.argmax(harm_amps_s)                                # get argmax
    return float(harm_frqs_s[max_i]), float(harm_amps_s[max_i])


def remove_spectral_tilt(frqs, log_spec, f0):
      # Apply mask
    freq_mask = (0.85*f0 <= frqs) & (frqs <= 4000)
    frqs_s = frqs[freq_mask]
    log_s = log_spec[freq_mask]

      # Fit polynome and subtract fn
    log_frqs = np.log2(frqs_s)
    a, b = np.polyfit(log_frqs, log_s, 1)
    flat_spec = log_s - (a*log_frqs + b)

    return frqs_s, flat_spec


  # Reinforced overtone detection (4th to 12th harmonic)
def detect_overtone(frqs_s, flat_spec, f0, local_thresh, global_thresh):
    flat_amps = np.full(14, -np.inf)
    harm_frqs = np.zeros(14)

      # Narrowing down peaks and saving for analysis (3 and 13 are needed for neighour values)
    for k in range(3, 14):
      frq, flat_amp = narrowdown_freq(frqs_s, flat_spec, k*f0, 0.25*f0)
      harm_frqs[k] = frq
      flat_amps[k] = flat_amp

      # Finding strongest harmonic (suspicious)
    max_k = 4
    for k in range(5, 13):
      if flat_amps[k] > flat_amps[max_k]:
        max_k = k

      # Checking conditions for enhanced overtone
    max_neighbor = max(flat_amps[max_k-1], flat_amps[max_k+1])
    excess_db = flat_amps[max_k] - max_neighbor
    global_prom = flat_amps[max_k] - np.median(flat_spec)

    if excess_db > local_thresh and global_prom > global_thresh:
      return max_k, float(harm_frqs[max_k]), float(excess_db)
    else:
      return 0, 0.0, 0.0          # No enhanced overtone found


def anal_chunk(x, Fs, z_coef):
      # Analyze vaw
    x = apply_hanning(x)
    x_zpad = pad_zero(x, z_coef)
    log_spec = calc_log_spec(x_zpad)
    frqs = np.fft.rfftfreq(len(x_zpad), 1 / Fs)

      # Find f0
    f0 = estim_f0(log_spec, Fs)
    f0, _ = narrowdown_freq(frqs, log_spec, f0, 0.15 * f0)

      # Detect reinforced overtone
    frqs_s, flat_spec = remove_spectral_tilt(frqs, log_spec, f0)
    harm_num, harm_frq, excess_db = detect_overtone(frqs_s, flat_spec, f0, 10, 25)

    return harm_num, harm_frq, excess_db, f0


def decode_recording(x, Fs):
      # Normalization
    x = x/np.max(np.abs(x))

    chunk_size = int(0.1 * Fs)
    half_sec = int(0.5 * Fs)
    num_half_secs = len(x) // half_sec
    bits = ""

      # Bit by bit append to bits string
    for s in range(num_half_secs):
      mid_start = s*half_sec + 2*chunk_size    # middle 0.1s (0.2s - 0.3s)
      chunk = x[mid_start : mid_start+chunk_size]
      harm_num, _, _, _ = anal_chunk(chunk, Fs, 20)

      if harm_num == 5:
        bits += "0"
      elif harm_num == 6:
        bits += "1"
      elif harm_num == 8:   # STOP signal
        break

      # Decoding bits to ascii
    msg = ""
    for i in range(0, len(bits) - 7, 8):
      byte = bits[i : i+8]
      msg += chr(int(byte, 2))

    return msg


def apply_tukey(x):
    w = tukey(len(x), alpha=0.1)
    return x*w


def load_and_process_wav(filepath, Fs):
    _, audio = wavfile.read(filepath)
    half_sec = int(0.5*Fs)
      # Splicing and normalizing
    audio = audio[:half_sec]
    audio = audio / np.max(np.abs(audio))
    return apply_tukey(audio)


def splice_recording(x, chunk_size, hop):
    num_chunks = (len(x)-chunk_size) // hop+1
    chunks = np.zeros((num_chunks, chunk_size))

    for i in range(num_chunks):
      start = i*hop
      chunks[i] = x[start : start + chunk_size]
    return chunks


def neutralize_chunk(x, Fs, z_coef):
    x = apply_hanning(x)
    X_fft = np.fft.rfft(x)
    frqs = np.fft.rfftfreq(len(x), 1/Fs)

      # Analyzing chunk void of overtone detection
    x_pad = pad_zero(x, z_coef)
    log_pad = calc_log_spec(x_pad)
    frqs_pad = np.fft.rfftfreq(len(x_pad), 1/Fs)

    f0 = estim_f0(log_pad, Fs)
    f0, _ = narrowdown_freq(frqs_pad, log_pad, f0, 0.15*f0)
    frqs_s, flat_pad = remove_spectral_tilt(frqs_pad, log_pad, f0)

      # For every analyzed harmonic
    for k in range(4, 13):
        # Get neighbouring overtone amps
      harm_frq, harm_amp = narrowdown_freq(frqs_s, flat_pad, k*f0, 0.25*f0)
      _, prev_amp = narrowdown_freq(frqs_s, flat_pad, (k-1)*f0, 0.25*f0)
      _, next_amp = narrowdown_freq(frqs_s, flat_pad, (k+1)*f0, 0.25*f0)
      ref_amp = max(prev_amp, next_amp)

        # Flatten potent overtones
      if harm_amp > ref_amp:
        drop_db = harm_amp-ref_amp
        mask = (harm_frq - 0.25*f0 <= frqs) & (frqs <= harm_frq + 0.25*f0)
          # inverse operation to our dB conversion
        X_fft[mask] /= 10**(drop_db/20)

    return np.fft.irfft(X_fft)


def neutralize_overtones(x, Fs, z_coef):
    x = x/np.max(np.abs(x))
    chunk_size = int(0.1*Fs)
    hop = chunk_size // 2
    x_clean = np.zeros_like(x)

    chunks = splice_recording(x, chunk_size, hop)
    for i, chunk in enumerate(chunks):
      start = i * hop
      x_clean[start : start+chunk_size] += neutralize_chunk(chunk, Fs, z_coef)

    return x_clean
    
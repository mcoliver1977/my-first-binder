"""
modem_qpsk_pedagogique.py

Script Python autonome et pédagogique :
- Paramètres calculés automatiquement à partir du capteur
- Chaîne complète QPSK : bits -> mapping -> upsample -> RRC TX
- Canal configurable : AWGN, CFO, clock ppm, phase noise, multipath
- RRC RX (matched filter)
- Synchronisation temporelle (Gardner) et synchronisation de phase (Costas)
- Visualisations interactives avec Plotly
- Calcul du BER

Usage :
    python modem_qpsk_pedagogique.py

Les paramètres principaux sont regroupés dans la section `config` et `channel`.
Modifie-les pour expérimenter.
"""

import numpy as np
import plotly.graph_objects as go
from scipy.signal import upfirdn
import math
import sys

# ---------------------------
# 1) CONFIGURATION GLOBALE
# ---------------------------
config = {
    "sensor_rate": 790e3,        # 790 kSamples/s (capteur)
    "bits_per_sample": 16,       # bits par sample
    "num_symbols": 20000,        # nombre de symboles à simuler
    "sps": 4,                    # samples per symbol (suréchantillonnage)
    "rolloff": 0.35,             # roll-off du RRC
    "span": 8,                   # span du RRC en symboles (durée du filtre)
    "seed": 1,                   # graine RNG pour reproductibilité
}

# Canal configurable (modifiable)
channel = {
    "snr_db": 30.0,          # SNR par défaut (modifiable)
    "cfo_hz": 200.0,         # Carrier Frequency Offset en Hz
    "clock_ppm": 5.0,        # dérive d'horloge en ppm
    "phase_noise": 0.001,    # amplitude du bruit de phase (marche aléatoire)
    "multipath": False       # activer un écho simple
}

np.random.seed(config["seed"])

# ---------------------------
# 2) CALCUL AUTOMATIQUE DES DÉBITS
# ---------------------------
bitrate = config["sensor_rate"] * config["bits_per_sample"]      # bits/s
symbol_rate = bitrate / 2.0                                      # QPSK = 2 bits/symbole
fs = symbol_rate * config["sps"]                                 # fréquence d'échantillonnage du modem

print(f"Débit binaire : {bitrate/1e6:.3f} Mbit/s")
print(f"Débit symbole : {symbol_rate/1e6:.3f} Msymboles/s")
print(f"Fréquence d'échantillonnage modem : {fs/1e6:.3f} MHz")

# ---------------------------
# 3) GÉNÉRATION DES BITS
# ---------------------------
num_bits = config["num_symbols"] * 2  # 2 bits par symbole en QPSK
bits = np.random.randint(0, 2, num_bits)

# Visualisation interactive des premiers bits
def plot_bits(bits, n=50):
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=bits[:n], mode="lines+markers"))
    fig.update_layout(title="Premiers bits générés", xaxis_title="Index", yaxis_title="Bit")
    fig.show()

# ---------------------------
# 4) MAPPING QPSK (Gray)
# ---------------------------
def qpsk_map(bits):
    """
    Gray mapping QPSK :
      00 ->  1 + 1j
      01 -> -1 + 1j
      11 -> -1 - 1j
      10 ->  1 - 1j
    Normalisation par sqrt(2) pour puissance 1.
    """
    pairs = bits.reshape((-1, 2))
    mapping = {
        (0,0): 1+1j,
        (0,1): -1+1j,
        (1,1): -1-1j,
        (1,0): 1-1j
    }
    syms = np.array([mapping[tuple(b)] for b in pairs]) / np.sqrt(2)
    return syms

# ---------------------------
# 5) FILTRE RRC (commenté, pédagogique)
# ---------------------------
def rrc_filter(beta, span, sps):
    """
    Construit un filtre Root Raised Cosine (RRC)
    ------------------------------------------------
    beta : roll-off (0 à 1)
    span : durée du filtre en nombre de symboles
    sps  : samples per symbol (suréchantillonnage)

    Étapes :
    1) On définit la longueur en échantillons : N = span * sps
    2) On construit un axe temporel centré t (en symbol durations)
    3) On calcule la réponse impulsionnelle h(t) en traitant
       les cas singuliers t=0 et t=±1/(4β) pour éviter les divisions par zéro
    4) On normalise l'énergie du filtre (sum |h|^2 = 1)
    """
    # 1) longueur (nombre d'échantillons total autour de 0)
    N = span * sps

    # 2) axe temporel centré (pas = 1/sps symbol duration)
    # on ajoute +1 pour inclure l'extrémité droite (symétrie)
    t = np.arange(-N/2, N/2 + 1) / float(sps)

    h = np.zeros_like(t, dtype=float)

    # 3) calcul coefficient par coefficient
    for i, ti in enumerate(t):
        # CAS 1 : ti == 0 (limite)
        if abs(ti) < 1e-12:
            # limite analytique quand t -> 0
            h[i] = 1.0 - beta + (4.0 * beta / np.pi)
        # CAS 2 : ti == ±1/(4β) (limite)
        elif beta != 0 and abs(abs(ti) - 1.0/(4.0*beta)) < 1e-12:
            # formule limite pour éviter division par zéro
            h[i] = (beta/np.sqrt(2.0)) * (
                ((1.0 + 2.0/np.pi) * np.sin(np.pi/(4.0*beta))) +
                ((1.0 - 2.0/np.pi) * np.cos(np.pi/(4.0*beta)))
            )
        else:
            # formule générale du RRC (inverse de la transformée)
            numerator = (
                np.sin(np.pi * ti * (1.0 - beta)) +
                4.0 * beta * ti * np.cos(np.pi * ti * (1.0 + beta))
            )
            denominator = (
                np.pi * ti * (1.0 - (4.0 * beta * ti)**2)
            )
            h[i] = numerator / denominator

    # 4) normalisation : énergie unitaire
    h = h / np.sqrt(np.sum(h*h))
    return h

# ---------------------------
# 6) UPSAMPLING + RRC TX
# ---------------------------
def tx_chain(bits, config):
    symbols = qpsk_map(bits)
    sps = config["sps"]
    up = upfirdn([1], symbols, up=sps)  # insère (sps-1) zéros entre symboles
    rrc_tx = rrc_filter(config["rolloff"], config["span"], config["sps"])
    # convolution (filtrage) : mise en forme en bande de base
    tx_signal = np.convolve(up, rrc_tx, mode="same")
    return tx_signal, symbols, up, rrc_tx

# ---------------------------
# 7) CANAL CONFIGURABLE
# ---------------------------
def add_cfo(signal, cfo_hz, fs):
    """Applique un décalage de fréquence (CFO) : multiplication par exp(j*2π*f*t)."""
    n = np.arange(len(signal))
    t = n / fs
    return signal * np.exp(1j * 2.0 * np.pi * cfo_hz * t)

def add_phase_noise(signal, phase_noise_amp):
    """Ajoute un bruit de phase modélisé comme une marche aléatoire (random walk)."""
    # marche aléatoire : cumul de petites variations gaussiennes
    noise = np.cumsum(np.random.randn(len(signal)) * phase_noise_amp)
    return signal * np.exp(1j * noise)

def apply_clock_ppm(signal, ppm):
    """
    Simule une dérive d'horloge (ppm).
    On effectue un rééchantillonnage simple par interpolation linéaire.
    ppm : parts per million (ex : 5 -> 5 ppm)
    """
    if abs(ppm) < 1e-12:
        return signal
    factor = 1.0 + ppm * 1e-6
    # indices rééchantillonnés
    idx = np.arange(0, len(signal)) * factor
    idx = np.clip(idx, 0, len(signal)-1)
    # interpolation linéaire (complexe)
    real = np.interp(idx, np.arange(len(signal)), np.real(signal))
    imag = np.interp(idx, np.arange(len(signal)), np.imag(signal))
    return real + 1j*imag

def add_awgn(signal, snr_db):
    """Ajoute du bruit AWGN pour atteindre le SNR demandé (en dB)."""
    power = np.mean(np.abs(signal)**2)
    snr_linear = 10.0**(snr_db/10.0)
    noise_power = power / snr_linear
    noise = np.sqrt(noise_power/2.0) * (np.random.randn(len(signal)) + 1j*np.random.randn(len(signal)))
    return signal + noise

# ---------------------------
# 8) FILTRE RRC RX (matched filter)
# ---------------------------
# On réutilise rrc_filter pour construire le filtre du récepteur.
# Le filtre du récepteur est identique (RRC) : RRC_tx * RRC_rx = RC (Raised Cosine)

# ---------------------------
# 9) SYNCHRONISATION TEMPORELLE : GARDNER
# ---------------------------
def fractional_sample(signal, idx):
    """
    Interpolation linéaire simple pour obtenir une valeur complexe à un indice fractionnaire.
    idx peut être flottant.
    """
    if idx < 0:
        return signal[0]
    if idx >= len(signal)-1:
        return signal[-1]
    i0 = int(np.floor(idx))
    frac = idx - i0
    return (1-frac)*signal[i0] + frac*signal[i0+1]

def gardner_timing_recovery(signal, sps, n_iterations=None, mu_init=0.0, gain=0.01):
    """
    Implémentation pédagogique de Gardner.
    - signal : signal filtré (après RRC RX)
    - sps : samples per symbol
    - mu_init : offset fractionnaire initial (entre -0.5 et 0.5)
    - gain : gain de la boucle (petit, ex 0.01)
    Retour :
      - recovered_symbols : échantillons synchronisés (complexes)
      - mu_history : historique des corrections mu
    Remarque pédagogique : cette implémentation est simple et vise la clarté.
    """
    N = len(signal)
    # position d'échantillonnage (indice flottant)
    idx = 0.0 + sps/2.0 + mu_init  # démarrer au premier symbole "plein"
    mu = mu_init
    recovered = []
    mu_history = []

    # nombre d'itérations (par défaut on parcourt tout le signal)
    if n_iterations is None:
        n_iterations = int((N - sps) / sps)

    for _ in range(n_iterations):
        # indices fractionnaires pour start, mid, end
        i_start = idx
        i_mid = idx + sps/2.0
        i_end = idx + sps

        if i_end >= N-1:
            break

        # interpolation pour obtenir les échantillons
        start = fractional_sample(signal, i_start)
        mid = fractional_sample(signal, i_mid)
        end = fractional_sample(signal, i_end)

        # erreur Gardner (pédagogique) : produit scalaire réel
        err = (np.real(start) - np.real(end)) * np.real(mid) + (np.imag(start) - np.imag(end)) * np.imag(mid)
        # mise à jour mu
        mu += gain * err
        mu_history.append(mu)

        # avancer l'index : sps + mu (mu peut être négatif)
        idx += sps + mu

        # stocker l'échantillon central (symbole estimé)
        recovered.append(mid)

    return np.array(recovered), np.array(mu_history)

# ---------------------------
# 10) BOUCLE DE COSTAS (synchronisation de phase)
# ---------------------------
def costas_loop(signal, loop_gain=0.01):
    """
    Boucle de Costas simple pour QPSK.
    - signal : suite d'échantillons symboles (complexes)
    - loop_gain : gain de la boucle
    Retour :
      - corrected : signal corrigé en phase
      - phase_history : historique de la phase estimée
    """
    phase = 0.0
    corrected = []
    phase_history = []

    for x in signal:
        # corriger par l'estimation de phase courante
        z = x * np.exp(-1j * phase)

        # erreur de phase pour QPSK (pédagogique)
        # on utilise une erreur proportionnelle à la différence entre
        # signes des composantes pour détecter la rotation
        err = np.sign(np.real(z)) * np.imag(z) - np.sign(np.imag(z)) * np.real(z)

        # mise à jour de la phase
        phase += loop_gain * err
        phase_history.append(phase)

        # sortie corrigée
        corrected.append(z)

    return np.array(corrected), np.array(phase_history)

# ---------------------------
# 11) DÉCISION ET REMAPPING
# ---------------------------
def qpsk_demap(symbols):
    """
    Démapping dur QPSK (Gray) : retourne un tableau de bits (0/1).
    On suppose symboles normalisés (±1/√2 ± j±1/√2).
    """
    bits_out = []
    for s in symbols:
        re = np.real(s)
        im = np.imag(s)
        # décision sur les signes
        b0 = 0 if re >= 0 else 1
        b1 = 0 if im >= 0 else 1
        # mapping inverse : (b0,b1) correspond à la table Gray utilisée
        # Rappel mapping :
        # (0,0):  1+1j
        # (0,1): -1+1j
        # (1,1): -1-1j
        # (1,0):  1-1j
        # Ici on a b0 = bit I (0 si +, 1 si -), b1 = bit Q (0 si +, 1 si -)
        bits_out.extend([b0, b1])
    return np.array(bits_out, dtype=int)

# ---------------------------
# 12) FONCTION PRINCIPALE : CHAÎNE COMPLÈTE
# ---------------------------
def run_simulation(config, channel, verbose=True):
    # 1) TX chain
    tx_signal, symbols, upsampled, rrc_tx = tx_chain(bits, config)
    if verbose:
        print("TX chain construite.")

    # 2) Canal configurable
    sig = tx_signal.copy()
    # CFO
    if abs(channel["cfo_hz"]) > 0:
        sig = add_cfo(sig, channel["cfo_hz"], fs)
    # phase noise
    if channel["phase_noise"] > 0:
        sig = add_phase_noise(sig, channel["phase_noise"])
    # clock ppm
    if abs(channel["clock_ppm"]) > 0:
        sig = apply_clock_ppm(sig, channel["clock_ppm"])
    # multipath simple
    if channel["multipath"]:
        echo = 0.1 * np.roll(sig, 3)  # écho retardé de 3 échantillons
        sig = sig + echo
    # AWGN
    rx_signal = add_awgn(sig, channel["snr_db"])
    if verbose:
        print("Signal passé dans le canal (CFO, phase noise, ppm, AWGN).")

    # 3) RRC RX (matched filter)
    rrc_rx = rrc_filter(config["rolloff"], config["span"], config["sps"])
    rx_filtered = np.convolve(rx_signal, rrc_rx, mode="same")
    if verbose:
        print("Filtrage RRC RX appliqué (matched filter).")

    # 4) Diagramme de l'oeil (on renvoie une matrice pour visualiser)
    # On prend une portion raisonnable pour l'oeil
    eye_len = min(2000, len(rx_filtered))
    eye_matrix = rx_filtered[:eye_len].reshape(-1, config["sps"])

    # 5) Gardner timing recovery
    recovered_symbols, mu_hist = gardner_timing_recovery(rx_filtered, config["sps"], mu_init=0.0, gain=0.001)
    if verbose:
        print(f"Gardner timing recovery : {len(recovered_symbols)} symboles récupérés.")

    # 6) Costas loop
    costas_out, phase_hist = costas_loop(recovered_symbols, loop_gain=0.001)
    if verbose:
        print("Costas loop appliquée.")

    # 7) Décision et BER
    # On normalise la puissance avant décision (optionnel)
    # Décision dure
    decision_bits = qpsk_demap(costas_out)
    # Tronquer/aligner la longueur
    decision_bits = decision_bits[:num_bits]
    ber = np.mean(decision_bits != bits[:len(decision_bits)])
    if verbose:
        print(f"BER final : {ber:.3e}")

    # Renvoyer tout pour visualisation
    results = {
        "tx_signal": tx_signal,
        "upsampled": upsampled,
        "rrc_tx": rrc_tx,
        "rx_signal": rx_signal,
        "rx_filtered": rx_filtered,
        "eye_matrix": eye_matrix,
        "recovered_symbols": recovered_symbols,
        "mu_hist": mu_hist,
        "costas_out": costas_out,
        "phase_hist": phase_hist,
        "decision_bits": decision_bits,
        "ber": ber
    }
    return results

# ---------------------------
# 13) VISUALISATIONS PLOTLY (interactives)
# ---------------------------
def plot_impulsion(rrc):
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=rrc, mode="lines"))
    fig.update_layout(title="Impulsion RRC", xaxis_title="Échantillon", yaxis_title="Amplitude")
    fig.show()

def plot_signal_real(signal, n=500, title="Signal (partie réelle)"):
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=np.real(signal[:n]), mode="lines"))
    fig.update_layout(title=title, xaxis_title="Échantillon", yaxis_title="Amplitude")
    fig.show()

def plot_constellation(symbols, title="Constellation", npoints=5000):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.real(symbols[:npoints]), y=np.imag(symbols[:npoints]),
                             mode="markers", marker=dict(size=3)))
    fig.update_layout(title=title, xaxis_title="I", yaxis_title="Q", width=600, height=600)
    fig.show()

def plot_eye(eye_matrix):
    fig = go.Figure()
    for row in eye_matrix:
        fig.add_trace(go.Scatter(y=np.real(row), mode="lines", line=dict(width=1)))
    fig.update_layout(title="Diagramme de l'œil (après RRC RX)", xaxis_title="Échantillon intra-symbole", yaxis_title="Amplitude")
    fig.show()

def plot_history(hist, title="Historique"):
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=hist, mode="lines"))
    fig.update_layout(title=title, xaxis_title="Itération", yaxis_title="Valeur")
    fig.show()

# ---------------------------
# 14) MAIN
# ---------------------------
def main():
    print("Démarrage de la simulation QPSK pédagogique...")
    results = run_simulation(config, channel, verbose=True)

    # Visualisations interactives
    plot_impulsion(results["rrc_tx"])
    plot_signal_real(results["tx_signal"], n=500, title="Signal TX (partie réelle) après RRC TX")
    plot_signal_real(results["rx_signal"], n=500, title="Signal reçu (partie réelle) après canal")
    plot_eye(results["eye_matrix"])
    plot_history(results["mu_hist"], title="Historique de la correction de timing (Gardner)")
    plot_history(results["phase_hist"], title="Historique de la phase (Costas)")
    plot_constellation(results["costas_out"], title="Constellation après synchronisation complète")
    print(f"BER final affiché : {results['ber']:.3e}")

if __name__ == "__main__":
    # Exécution principale
    try:
        main()
    except Exception as e:
        print("Erreur lors de l'exécution :", e)
        sys.exit(1)

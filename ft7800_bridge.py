# python ft7800_bridge.py

import os
import sys
import ssl
import time
import threading
import numpy as np
import serial
import sounddevice as sd

# Python 3.12+ compatibility shim for pymumble_py3
if not hasattr(ssl, "wrap_socket"):
    def _wrap_socket(sock, keyfile=None, certfile=None, server_side=False,
                     cert_reqs=ssl.CERT_NONE, ssl_version=ssl.PROTOCOL_TLS_CLIENT,
                     ca_certs=None, do_handshake_on_connect=True,
                     suppress_ragged_eofs=True, ciphers=None):
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        if certfile:
            ctx.load_cert_chain(certfile=certfile, keyfile=keyfile)
        return ctx.wrap_socket(sock, server_side=server_side,
                               do_handshake_on_connect=do_handshake_on_connect,
                               suppress_ragged_eofs=suppress_ragged_eofs)
    ssl.wrap_socket = _wrap_socket

# Tell Windows Python 3.8+ where to find libopus-0.dll
script_dir = os.path.dirname(os.path.abspath(__file__))
os.add_dll_directory(script_dir)
os.environ["PATH"] = script_dir + os.pathsep + os.environ.get("PATH", "")

import pymumble_py3 as pymumble

# ================= CONFIGURATION =================
COM_PORT = "COM7"
MUMBLE_HOST = "127.0.0.1"
MUMBLE_PORT = 64738
BOT_NAME = "FT7800-Bridge"
TX_CHANNEL = "FT7800-TX"
MONITOR_CHANNEL = "FT7800-Monitor"

# Leave None to use Windows Default, or set exact substring e.g. "USB PnP Sound Device"
DIGIRIG_IN_NAME = "Microphone (USB Audio Device)"
DIGIRIG_OUT_NAME = "Speakers (USB Audio Device)"

SAMPLE_RATE = 48000       # Mumble native rate (48 kHz)
BLOCK_SIZE = 960          # 20 ms frames
PTT_TX_DELAY = 0.18       # 180 ms delay after keying RTS before sending audio
PTT_HANG_TIME = 0.25      # 250 ms hold after Mumble audio stops
RX_VOX_THRESHOLD = 0.055  # Minimum RMS to open squelch (speech is 0.06 - 0.18)
RX_NOISE_CEILING = 0.380  # Reject wideband FM static bursts (> 0.30)
MAX_RX_DURATION = 30.0    # Safety timeout if squelch ever sticks open
RX_HANG_TIME = 0.35       # 300 ms hold after FT-7800 squelch closes
TX_RX_GUARD_TIME = 0.35   # Ignore relay click for 350 ms after releasing radio PTT
# =================================================

def find_device(name_sub, kind):
    if not name_sub:
        return None
    for idx, dev in enumerate(sd.query_devices()):
        if name_sub.lower() in dev["name"].lower():
            if kind == "in" and dev["max_input_channels"] > 0:
                return idx
            if kind == "out" and dev["max_output_channels"] > 0:
                return idx
    raise RuntimeError(f"Audio device '{name_sub}' ({kind}) not found. Run 'python -m sounddevice' to check names.")

def is_fm_static(frames: np.ndarray, sample_rate: int = 48000) -> bool:
    """Returns True if audio is wideband FM hiss/static rather than voice."""
    x = frames.flatten().astype(np.float32)
    spectrum = np.abs(np.fft.rfft(x)) ** 2
    total_power = np.sum(spectrum) + 1e-12
    freqs = np.fft.rfftfreq(len(x), d=1.0 / sample_rate)
    hf_power = np.sum(spectrum[freqs > 4500])
    return (hf_power / total_power) > 0.18  # Voice is typically < 0.05; FM static is > 0.25

class FT7800Bridge:
    def __init__(self):
        self.ser = serial.Serial(COM_PORT, baudrate=9600, rtscts=False, dsrdtr=False)
        self.ser.rts = False  # Ensure radio starts in RX

        self.in_dev = find_device(DIGIRIG_IN_NAME, "in")
        self.out_dev = find_device(DIGIRIG_OUT_NAME, "out")

        self.state = "IDLE"  # IDLE | APP_TX | RADIO_RX
        self.last_app_audio = 0.0
        self.last_radio_audio = 0.0
        self.tx_keyed_at = 0.0
        self.tx_released_at = 0.0
        self.rx_started_at = 0.0
        self.squelch_locked_out = False
        self.noise_hit_count = 0
        self.rx_hit_count = 0
        self.silent_since = 0.0
        self.lock = threading.Lock()

        self.mumble = pymumble.Mumble(MUMBLE_HOST, BOT_NAME, port=MUMBLE_PORT)
        self.mumble.set_receive_sound(True)
        self.mumble.start()
        self.mumble.is_ready()

        # Move bot into FT7800-TX channel
        tx_chan = self.mumble.channels.find_by_name(TX_CHANNEL)
        tx_chan.move_in()

        # Configure Voice Target #1 to broadcast RX audio to BOTH TX and Monitor channels
        mon_chan = self.mumble.channels.find_by_name(MONITOR_CHANNEL)
        self.mumble.sound_output.set_whisper([tx_chan["channel_id"], mon_chan["channel_id"]], channel=True)
        print(f"[OK] Connected to Murmur. Bridging {TX_CHANNEL} (2-way) & {MONITOR_CHANNEL} (RX-only) via {COM_PORT}.")

    def set_ptt(self, active: bool):
        if self.ser.rts != active:
            self.ser.rts = active
            print(f"[PTT] {'KEYED (TX)' if active else 'RELEASED (RX)'}")

    def audio_loop(self):
        with sd.InputStream(device=self.in_dev, samplerate=SAMPLE_RATE, channels=1,
                            dtype="int16", blocksize=BLOCK_SIZE) as mic_stream, \
             sd.OutputStream(device=self.out_dev, samplerate=SAMPLE_RATE, channels=1,
                             dtype="int16", blocksize=BLOCK_SIZE) as spk_stream:

            silence = np.zeros((BLOCK_SIZE, 1), dtype="int16")

            while True:
                now = time.monotonic()

                # 1. Read incoming audio from FT-7800 (Digirig Mic)
                rx_frames, _ = mic_stream.read(BLOCK_SIZE)
                rms = float(np.sqrt(np.mean((rx_frames.astype(np.float32) / 32768.0) ** 2)))
                static_detected = is_fm_static(rx_frames, SAMPLE_RATE)
                # temp print live rms value once per second
                if int(now * 2) != int((now - 0.02) * 2):
                    print(f"Live RMS: {rms:.4f} | State: {self.state}")
                # 2. Check for incoming Mumble audio from users in FT7800-TX
                app_pcm = b""
                for user in list(self.mumble.users.values()):
                    if user["name"] == BOT_NAME:
                        continue
                    if user.sound.is_sound():
                        chunk = user.sound.get_sound(BLOCK_SIZE * 2)
                        if chunk and chunk.pcm:
                            app_pcm = chunk.pcm
                            break

                with self.lock:
                    is_voice = (rms > RX_VOX_THRESHOLD) and not static_detected

                    if self.state == "IDLE":
                        if app_pcm:
                            self.state = "APP_TX"
                            self.last_app_audio = now
                            self.tx_keyed_at = now
                            self.rx_hit_count = 0
                            self.noise_hit_count = 0
                            self.set_ptt(True)
                        elif (now - self.tx_released_at) > TX_RX_GUARD_TIME:
                            if is_voice:
                                self.rx_hit_count += 1
                                if self.rx_hit_count >= 5: # 100 ms of sustained voice (ignores brief squelch thumps)
                                    self.state = "RADIO_RX"
                                    self.last_radio_audio = now
                                    self.rx_hit_count = 0
                                    self.noise_hit_count = 0
                                    print(f"[RX] Squelch opened (RMS={rms:.4f})")
                            else:
                                self.rx_hit_count = 0

                    elif self.state == "APP_TX":
                        if app_pcm:
                            self.last_app_audio = now
                        if (now - self.last_app_audio) > PTT_HANG_TIME:
                            self.set_ptt(False)
                            self.tx_released_at = now
                            self.state = "IDLE"
                        elif (now - self.tx_keyed_at) >= PTT_TX_DELAY and app_pcm:
                            samples = np.frombuffer(app_pcm, dtype="int16").reshape(-1, 1)
                            spk_stream.write(samples)
                        else:
                            spk_stream.write(silence)

                    elif self.state == "RADIO_RX":
                        if static_detected:
                            self.noise_hit_count += 1
                            if self.noise_hit_count >= 3:
                                self.state = "IDLE"
                                self.noise_hit_count = 0
                                print("[RX] Squelch closed (carrier dropped)")
                        else:
                            self.noise_hit_count = 0
                            if is_voice:
                                self.last_radio_audio = now

                            if (now - self.last_radio_audio) > RX_HANG_TIME:
                                self.state = "IDLE"
                                print("[RX] Squelch closed")
                            else:
                                self.mumble.sound_output.add_sound(rx_frames.tobytes())

    def close(self):
        self.set_ptt(False)
        self.ser.close()

if __name__ == "__main__":
    bridge = FT7800Bridge()
    try:
        bridge.audio_loop()
    except KeyboardInterrupt:
        print("\nShutting down bridge...")
    finally:
        bridge.close()

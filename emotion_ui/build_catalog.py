"""Build emotion_ui/song_catalog.json from the MP3s in WD_INNOVATIVE/songs.

Run once (or whenever songs are added):  python -m emotion_ui.build_catalog
Needs librosa; the web app itself only reads the JSON it writes.

Key and mode: chromagram correlated with the 24 Krumhansl-Kessler key profiles.
Tempo: beat tracking on onset strength. Energy: mean RMS.
Valence/arousal are starting estimates from mode, tempo and energy; listener
ratings adjust them per listener at run time.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SONG_DIR = os.path.join(ROOT, "WD_INNOVATIVE", "songs")
OUT = os.path.join(HERE, "song_catalog.json")

PITCHES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

# Song details and moods from the original Eel player (WD_INNOVATIVE/code.js).
META = {
    "ban ja rani.mp3": ("Ban Ja Tu Meri Rani", "Guru Randhawa", "Tumhari Sulu (2017)", "angry", 1),
    "Banduk meri laila.mp3": ("Banduk Meri Laila", "Ash King, Jigar Saraiya", "A Gentleman (2017)", "angry", 2),
    "barish.mp3": ("Baarish", "Ash King, Shashaa Tirupati", "Half Girlfriend (2017)", "angry", 3),
    "haareya.mp3": ("Haareya", "Arijit Singh", "Meri Pyaari Bindu (2017)", "happy", 4),
    "ik vari aa.mp3": ("Ik Vaari Aa", "Arijit Singh", "Raabta (2017)", "happy", 5),
    "main tera.mp3": ("Main Tera Boyfriend", "Arijit Singh, Neha Kakkar, Meet Bros", "Raabta (2017)", "sad", 6),
    "mercy.mp3": ("Mercy", "Badshah", "Single (2017)", "sad", 7),
    "musafir.mp3": ("Musafir", "KK", "Shab (2017)", "sad", 8),
    "o sathi.mp3": ("O Saathi", "Arijit Singh", "Shab (2017)", "neutral", 9),
    "phir bhi.mp3": ("Phir Bhi Tumko Chaahunga", "Arijit Singh, Shashaa Tirupati", "Half Girlfriend (2017)", "neutral", 10),
    "rabta.mp3": ("Raabta", "", "", None, None),
    "soja jara.mp3": ("Soja Zara", "", "", None, None),
    "suit suit.mp3": ("Suit Suit", "", "", None, None),
    # Added by the team in December 2026 (moods are our first guess; change them if you disagree).
    "Stephane_Grappelli__St._Louis_Blues.mp3": ("St. Louis Blues", "St\u00e9phane Grappelli", "", "neutral", 11),
    "Beethoven_-_Moonlight_Sonata_FULL.mp3": ("Moonlight Sonata", "Ludwig van Beethoven", "Piano Sonata No. 14 (1801)", "sad", 12),
    "George_Baker_Selection_Paloma_Blanca_1975_-_Love_Me_Like_I_Love_You.mp3": ("Love Me Like I Love You", "George Baker Selection", "Paloma Blanca (1975)", "happy", 13),
    "George_Baker_Selection_Paloma_Blanca_1975_-_Some_Words.mp3": ("Some Words", "George Baker Selection", "Paloma Blanca (1975)", "happy", 14),
}


# Corrections where the automatic analysis is known to be wrong (half/double tempo, wrong key).
OVERRIDES = {
    # Adagio sostenuto in C# minor; beat tracking doubles the tempo of the slow triplets.
    "Beethoven_-_Moonlight_Sonata_FULL.mp3": {"key": "C#", "mode": "minor", "tempo": 54},
}


def estimate_key(chroma_mean):
    best = None
    for i in range(12):
        for mode, prof in (("major", MAJOR), ("minor", MINOR)):
            r = np.corrcoef(chroma_mean, np.roll(prof, i))[0, 1]
            if best is None or r > best[0]:
                best = (r, PITCHES[i], mode)
    return best


def analyse(path):
    import librosa
    y, sr = librosa.load(path, sr=22050, mono=True, offset=20.0, duration=90.0)
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr).mean(axis=1)
    r, tonic, mode = estimate_key(chroma)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    tempo = float(np.atleast_1d(tempo)[0])
    rms = float(librosa.feature.rms(y=y).mean())
    return {"key": tonic, "mode": mode, "key_confidence": round(float(r), 2),
            "tempo": round(tempo), "energy": rms}


def main():
    songs = []
    for i, fname in enumerate(sorted(os.listdir(SONG_DIR), key=str.lower)):
        if not fname.lower().endswith(".mp3"):
            continue
        title, artist, album, mood, art = META.get(fname, (os.path.splitext(fname)[0].title(), "", "", None, None))
        feats = analyse(os.path.join(SONG_DIR, fname))
        feats.update(OVERRIDES.get(fname, {}))
        songs.append(dict(id=i, file=fname, title=title, artist=artist, album=album,
                          original_mood=mood, art=art, **feats))
        print(fname, feats)
    # Normalise energy and tempo to 0..1 across the library, then estimate valence/arousal.
    e = np.array([s["energy"] for s in songs]); t = np.array([s["tempo"] for s in songs], float)
    en = (e - e.min()) / (np.ptp(e) or 1)
    tn = np.clip((t - 60) / 120, 0, 1)
    for s, ei, ti in zip(songs, en, tn):
        s["energy"] = round(float(ei), 2)
        s["arousal"] = round(float(0.55 * ti + 0.45 * ei), 2)
        s["valence"] = round(float((0.65 if s["mode"] == "major" else 0.35) + 0.25 * (ti - 0.5)), 2)
        # Relative keys and half/double tempo are common errors; flag weak key fits.
        s["uncertain"] = s["key_confidence"] < 0.6
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"songs": songs}, f, indent=1, ensure_ascii=False)
    print("wrote", OUT, len(songs), "songs")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Multi-language video dubbing tool.

Pipeline: video -> Whisper transcription (timestamped, chunked/resumable)
-> translation (Argos offline, Google fallback) -> voice (Muse TTS / Edge TTS)
-> timing-fit each 60s block -> subtitles (optional) -> dubbed MP4.

CLI:
  python dubbing_tool.py input.mp4 --source ur --target en --voice male --subtitles
  python dubbing_tool.py input.mp4 --source auto --target es --sample
"""
import argparse, asyncio, json, os, re, ssl, subprocess, sys, time, wave

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get('WHISPER_MODEL', os.path.expanduser('~/workspace/models/faster-whisper-small'))

# code -> (name, Muse TTS language or None, Edge TTS voice male, Edge TTS voice female)
LANGUAGES = {
    'en': ('English',    'en', 'en-US-GuyNeural',      'en-US-AriaNeural'),
    'ur': ('Urdu',       None, 'ur-PK-AsadNeural',     'ur-PK-UzmaNeural'),
    'hi': ('Hindi',      'hi', 'hi-IN-MadhurNeural',   'hi-IN-SwaraNeural'),
    'ar': ('Arabic',     'ar', 'ar-SA-HamedNeural',    'ar-SA-ZariyahNeural'),
    'es': ('Spanish',    'es', 'es-ES-AlvaroNeural',   'es-ES-ElviraNeural'),
    'fr': ('French',     'fr', 'fr-FR-HenriNeural',    'fr-FR-DeniseNeural'),
    'de': ('German',     'de', 'de-DE-ConradNeural',   'de-DE-KatjaNeural'),
    'pt': ('Portuguese', 'pt', 'pt-BR-AntonioNeural',  'pt-BR-FranciscaNeural'),
    'it': ('Italian',    'it', 'it-IT-DiegoNeural',    'it-IT-ElsaNeural'),
    'nl': ('Dutch',      'nl', 'nl-NL-MaartenNeural',  'nl-NL-ColetteNeural'),
    'bn': ('Bengali',    'bn', 'bn-IN-BashkarNeural',  'bn-IN-TanishaaNeural'),
    'zh': ('Chinese',    'zh', 'zh-CN-YunxiNeural',    'zh-CN-XiaoxiaoNeural'),
    'ja': ('Japanese',   'ja', 'ja-JP-KeitaNeural',    'ja-JP-NanamiNeural'),
    'ko': ('Korean',     'ko', 'ko-KR-InJoonNeural',   'ko-KR-SunHiNeural'),
    'tr': ('Turkish',    'tr', 'tr-TR-AhmetNeural',    'tr-TR-EmelNeural'),
    'id': ('Indonesian', 'id', 'id-ID-ArdiNeural',     'id-ID-GadisNeural'),
    'ms': ('Malay',      'ms', 'ms-MY-OsmanNeural',    'ms-MY-YasminNeural'),
    'th': ('Thai',       'th', 'th-TH-NiwatNeural',    'th-TH-PremwadeeNeural'),
    'vi': ('Vietnamese', 'vi', 'vi-VN-NamMinhNeural',  'vi-VN-HoaiMyNeural'),
    'pl': ('Polish',     'pl', 'pl-PL-MarekNeural',    'pl-PL-ZofiaNeural'),
    'he': ('Hebrew',     'he', 'he-IL-AvriNeural',     'he-IL-HilaNeural'),
    'ta': ('Tamil',      'ta', 'ta-IN-ValluvarNeural', 'ta-IN-PallaviNeural'),
    'te': ('Telugu',     'te', 'te-IN-MohanNeural',    'te-IN-ShrutiNeural'),
    'kn': ('Kannada',    'kn', 'kn-IN-GaganNeural',    'kn-IN-SapnaNeural'),
    'mr': ('Marathi',    'mr', 'mr-IN-ManoharNeural',  'mr-IN-AarohiNeural'),
    'tl': ('Tagalog',    'tl', 'fil-PH-AngeloNeural',  'fil-PH-BlessicaNeural'),
    'ru': ('Russian',    None, 'ru-RU-DmitryNeural',   'ru-RU-SvetlanaNeural'),
    'fa': ('Persian',    None, 'fa-IR-FaridNeural',    'fa-IR-DilaraNeural'),
    'pa': ('Punjabi',    None, 'pa-IN-OjasNeural',     'pa-IN-VaaniNeural'),
}
CLAUDE_VOICES = {'male': 'avocado_v2:casper', 'female': 'avocado_v2:MAI_01'}
# Voice-change styles (Muse TTS voices); Edge TTS languages use gender voice.
VOICE_STYLES = {
    'male': {
        'confident': 'avocado_v2:casper',    # Confident Trumpet (default)
        'friendly': 'avocado_v2:MAI_03',     # Helio
        'deep': 'avocado_v2:magnus',         # Boomy Mountain (British)
        'casual': 'avocado_v2:ronan',        # Fluid Hammock
        'professional': 'avocado_v2:chip',   # Warm Pebble
        'wise': 'avocado_v2:TruthTeller',    # Wise Lighthouse
    },
    'female': {
        'warm': 'avocado_v2:MAI_01',         # Aria (default)
        'soothing': 'avocado_v2:isabella',   # Soothing Ribbon (British)
        'energetic': 'avocado_v2:lumi',      # Bubbly Pompom
        'confident': 'avocado_v2:melody',    # Dynamic Sparkler
        'friendly': 'avocado_v2:Lily',       # Mellow Saxophone
    },
}


def detect_speaker_gender(audio_wav):
    """Estimate speaker gender from median pitch (autocorrelation).
    Returns ('male'|'female', median_hz). Male ~85-155Hz, female ~165-255Hz."""
    import numpy as np
    w = wave.open(audio_wav)
    sr = w.getframerate()
    audio = np.frombuffer(w.readframes(min(w.getnframes(), sr * 120)),
                          dtype=np.int16).astype(np.float32) / 32768.0
    pitches = []
    frame, hop = int(sr * 0.04), int(sr * 0.02)
    for start in range(0, len(audio) - frame, hop * 5):
        seg = audio[start:start + frame]
        if np.sqrt(np.mean(seg ** 2)) < 0.02:
            continue
        seg = seg - seg.mean()
        corr = np.correlate(seg, seg, mode='full')[frame - 1:]
        lo, hi = int(sr / 300), int(sr / 70)
        if hi >= len(corr):
            continue
        lag = lo + int(np.argmax(corr[lo:hi]))
        if corr[lag] > 0.3 * corr[0]:
            pitches.append(sr / lag)
    if not pitches:
        return 'male', 0
    median = float(np.median(pitches))
    return ('female' if median >= 160 else 'male'), round(median)



def run(cmd, **kw):
    subprocess.run(cmd, check=True, **kw)


def duration(path):
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                        '-of', 'csv=p=0', path], capture_output=True, text=True, check=True)
    return float(r.stdout.strip())


# ---------------------------------------------------------------- transcription
def transcribe(audio_wav, work, source_lang, progress, task='transcribe'):
    """Chunked (180s) faster-whisper transcription with per-chunk cache."""
    import numpy as np
    from faster_whisper import WhisperModel
    chunk_dir = os.path.join(work, 'chunks')
    os.makedirs(chunk_dir, exist_ok=True)
    total = duration(audio_wav)
    n_chunks = int(total // 180) + (1 if total % 180 > 1 else 0)
    model = None
    segments = []
    detected = source_lang
    for ci in range(n_chunks):
        cache = os.path.join(chunk_dir, f'chunk-{ci:03d}-{task}.json')
        if os.path.exists(cache):
            data = json.load(open(cache))
        else:
            chunk_wav = os.path.join(chunk_dir, f'chunk-{ci:03d}.wav')
            run(['ffmpeg', '-y', '-v', 'error', '-ss', str(ci * 180), '-i', audio_wav,
                 '-t', '180', '-ac', '1', '-ar', '16000', chunk_wav])
            if model is None:
                progress('Loading speech model…')
                model = WhisperModel(MODEL_DIR, device='cpu', compute_type='int8',
                                     cpu_threads=4, num_workers=1)
            w = wave.open(chunk_wav)
            audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
            lang = None if source_lang == 'auto' else source_lang
            segs, info = model.transcribe(audio, language=lang, task=task, beam_size=1,
                                          vad_filter=True, word_timestamps=False,
                                          condition_on_previous_text=False)
            rows = [{'start': round(s.start, 2), 'end': round(s.end, 2), 'text': s.text.strip()}
                    for s in segs]
            data = {'language': info.language, 'segments': rows}
            json.dump(data, open(cache, 'w'), ensure_ascii=False)
        detected = data.get('language', detected)
        for s in data['segments']:
            segments.append({'start': s['start'] + ci * 180, 'end': s['end'] + ci * 180,
                             'text': s['text']})
        progress(f'Transcribing… {min((ci + 1) * 180, int(total))}s / {int(total)}s')
    return segments, detected


# ---------------------------------------------------------------- translation
_argos_ready = {}

def _argos_translate(text, src, dst):
    import argostranslate.package as pkg
    import argostranslate.translate as tr
    key = (src, dst)
    if key not in _argos_ready:
        installed = {(p.from_code, p.to_code) for p in pkg.get_installed_packages()}
        # direct package, or pivot through English
        routes = [(src, dst)] if src == 'en' or dst == 'en' else [(src, 'en'), ('en', dst)]
        pkg.update_package_index()
        available = {(p.from_code, p.to_code): p for p in pkg.get_available_packages()}
        for route in routes:
            if route not in installed:
                if route not in available:
                    raise RuntimeError(f'No offline translation package for {route[0]}->{route[1]}')
                pkg.install_from_path(available[route].download())
        _argos_ready[key] = routes
    for a, b in _argos_ready[key]:
        text = tr.translate(text, a, b)
    return text


def translate_text(text, src, dst):
    if not text.strip() or src == dst:
        return text
    # Translate sentence by sentence: long ASR blocks get truncated/garbled otherwise.
    # ASR often has no punctuation, so also chunk by ~25 words.
    parts = re.split(r'(?<=[.!?؟۔])\s+', text.strip())
    chunks = []
    for p in parts:
        words = p.split()
        for i in range(0, len(words), 25):
            chunks.append(' '.join(words[i:i + 25]))
    try:
        return ' '.join(_argos_translate(c, src, dst) for c in chunks if c.strip())
    except Exception:
        pass
    # Fallback: Google Translate via deep-translator (works on a normal connection)
    from deep_translator import GoogleTranslator
    last = None
    for attempt in range(4):
        try:
            return GoogleTranslator(source=src, target=dst).translate(text[:4500])
        except Exception as e:  # rate limit etc.
            last = e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f'Translation failed {src}->{dst}: {last}')


# ---------------------------------------------------------------- voice
def synth_voice(text, target, gender, out_mp3, style=None):
    name, claude_lang, edge_m, edge_f = LANGUAGES[target]
    # Prefer Muse TTS where supported (proven quality); Edge TTS otherwise (Urdu, Russian…)
    if claude_lang and os.path.exists('/opt/hatch/bin/tts'):
        voice_id = VOICE_STYLES.get(gender, {}).get(style) or CLAUDE_VOICES[gender]
        run(['/opt/hatch/bin/tts', 'speak', '--voice', voice_id,
             '--language', claude_lang, '--speed', '108',
             '--output', os.path.abspath(out_mp3), '--text-stdin'],
            input=text.encode())
        return
    import edge_tts
    import edge_tts.communicate as comm
    cafile = os.environ.get('SSL_CERT_FILE')
    if cafile and os.path.exists(cafile):
        comm.SSL_CTX = ssl.create_default_context(cafile=cafile)
    voice = edge_m if gender == 'male' else edge_f

    async def _save():
        c = edge_tts.Communicate(text, voice, proxy=os.environ.get('https_proxy'))
        await c.save(out_mp3)
    asyncio.run(_save())


# ---------------------------------------------------------------- main pipeline
def dub_video(video_path, source='auto', target='en', gender='auto', style=None,
              subtitles=True, sample=False, job_dir=None, progress=lambda m: print(m, flush=True)):
    if target not in LANGUAGES:
        raise ValueError(f'Unsupported target language: {target}')
    job_dir = job_dir or os.path.join(BASE, 'jobs', time.strftime('%Y%m%d-%H%M%S'))
    os.makedirs(job_dir, exist_ok=True)
    work_video = os.path.join(job_dir, 'input.mp4')
    if sample:
        run(['ffmpeg', '-y', '-v', 'error', '-i', video_path, '-t', '60', '-c', 'copy', work_video])
    elif os.path.abspath(video_path) != os.path.abspath(work_video):
        run(['ffmpeg', '-y', '-v', 'error', '-i', video_path, '-c', 'copy', work_video])
    total = duration(work_video)
    progress(f'Video: {total:.0f}s, dubbing to {LANGUAGES[target][0]}…')

    audio = os.path.join(job_dir, 'audio16k.wav')
    run(['ffmpeg', '-y', '-v', 'error', '-i', work_video, '-vn', '-ac', '1', '-ar', '16000', audio])
    if gender == 'auto':
        gender, hz = detect_speaker_gender(audio)
        progress(f'Speaker auto-detect: {gender} voice (pitch ~{hz}Hz)')
    original_voice = (gender == 'original')
    # Whisper's built-in speech translation to English is far better than
    # ASR-then-MT for Urdu/Hindi etc. Use English as the bridge language,
    # then Argos en->target for other targets.
    bridge = not (source == target and source != 'auto')
    task = 'translate' if bridge and source != 'en' else 'transcribe'
    segments, detected = transcribe(audio, job_dir, source, progress, task=task)
    src = 'en' if bridge else (detected if source == 'auto' else source)
    progress(f'Source language: {src}, {len(segments)} speech segments')

    # 60-second blocks
    blocks = []
    t = 0
    while t < total:
        end = min(t + 60, total)
        text = ' '.join(s['text'] for s in segments if t <= s['start'] < end).strip()
        blocks.append({'start': t, 'end': end, 'source_text': text})
        t = end

    inputs, filters, labels, srt = [], [], [], []

    def ts(x):
        return f"{int(x//3600):02d}:{int(x%3600//60):02d}:{x%60:05.2f}".replace('.', ',')

    for i, b in enumerate(blocks):
        progress(f'Translating + voicing block {i + 1}/{len(blocks)}…')
        if not b['source_text']:
            continue
        text = translate_text(b['source_text'], src, target)
        b['text'] = text
        if original_voice:
            slot = b['end'] - b['start']
            sents = re.split(r'(?<=[.!?؟۔])\s+', text)
            words = sum(len(x.split()) for x in sents) or 1
            cur = b['start']
            for sent in sents:
                sd = slot * len(sent.split()) / words
                srt.append((cur, cur + sd, sent))
                cur += sd
            continue
        mp3 = os.path.join(job_dir, f'block-{i:03d}.mp3')
        if not (os.path.exists(mp3) and os.path.getsize(mp3) > 1000):
            synth_voice(text, target, gender, mp3, style=style)
        slot = b['end'] - b['start']
        tempo = max(0.95, min(1.35, duration(mp3) / slot))
        fitted = os.path.join(job_dir, f'block-{i:03d}-fit.wav')
        run(['ffmpeg', '-y', '-v', 'error', '-i', mp3, '-af',
             f'atempo={tempo:.4f},apad,atrim=0:{slot:.3f},aresample=44100', '-ac', '2', fitted])
        idx = len(inputs) // 2 + 1
        inputs += ['-i', fitted]
        delay = int(b['start'] * 1000)
        filters.append(f'[{idx}:a]adelay={delay}|{delay}[a{i}]')
        labels.append(f'[a{i}]')
        # subtitles proportional to sentence length
        sents = re.split(r'(?<=[.!?؟۔])\s+', text)
        words = sum(len(s.split()) for s in sents) or 1
        cur = b['start']
        for s in sents:
            sd = slot * len(s.split()) / words
            srt.append((cur, cur + sd, s))
            cur += sd

    json.dump(blocks, open(os.path.join(job_dir, 'blocks.json'), 'w'), ensure_ascii=False, indent=1)
    if original_voice:
        # Keep original voice/audio; only translated subtitles are added.
        out = os.path.join(job_dir, f'dubbed-{target}-original-voice.mp4')
        vf = []
        if subtitles and srt:
            srt_path = os.path.join(job_dir, 'subtitles.srt')
            with open(srt_path, 'w') as f:
                for n, (a, b_, txt) in enumerate(srt, 1):
                    f.write(f'{n}\n{ts(a)} --> {ts(b_)}\n{txt}\n\n')
            style_css = ("FontName=DejaVu Sans,FontSize=15,Bold=1,PrimaryColour=&HFFFFFF,"
                         "OutlineColour=&H80000000,BorderStyle=1,Outline=2,Shadow=1,Alignment=2,MarginV=18")
            vf = ['-vf', f"subtitles={srt_path}:force_style='{style_css}'"]
        progress('Rendering final video (original voice)…')
        run(['ffmpeg', '-y', '-v', 'error', '-i', work_video] + vf +
            ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p',
             '-c:a', 'aac', '-b:a', '160k', '-movflags', '+faststart', out])
        progress(f'Done: {out} ({duration(out):.0f}s)')
        return out
    if not labels:
        raise RuntimeError('No speech found in this video.')

    dub_wav = os.path.join(job_dir, 'dub.wav')
    mix = ''.join(labels) + f'amix=inputs={len(labels)}:duration=longest:normalize=0,apad,atrim=0:{total:.3f}[dub0]'
    fc = '[0:a]atrim=0:0.01[base];' + ';'.join(filters + [mix]) + \
         ';[base][dub0]amix=inputs=2:duration=longest:normalize=0[dub]'
    run(['ffmpeg', '-y', '-v', 'error', '-f', 'lavfi', '-i', 'anullsrc=r=44100:cl=stereo'] + inputs +
         ['-filter_complex', fc, '-map', '[dub]', '-t', str(total), dub_wav])

    out = os.path.join(job_dir, f'dubbed-{target}.mp4')
    vf = []
    if subtitles and srt:
        srt_path = os.path.join(job_dir, 'subtitles.srt')
        with open(srt_path, 'w') as f:
            for n, (a, b_, txt) in enumerate(srt, 1):
                f.write(f'{n}\n{ts(a)} --> {ts(b_)}\n{txt}\n\n')
        style = ("FontName=DejaVu Sans,FontSize=15,Bold=1,PrimaryColour=&HFFFFFF,"
                 "OutlineColour=&H80000000,BorderStyle=1,Outline=2,Shadow=1,Alignment=2,MarginV=18")
        vf = ['-vf', f"subtitles={srt_path}:force_style='{style}'"]
    progress('Rendering final video…')
    run(['ffmpeg', '-y', '-v', 'error', '-i', work_video, '-i', dub_wav,
         '-map', '0:v:0', '-map', '1:a:0'] + vf +
        ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p',
         '-c:a', 'aac', '-b:a', '160k', '-movflags', '+faststart', '-shortest', out])
    progress(f'Done: {out} ({duration(out):.0f}s)')
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Multi-language video dubbing tool')
    ap.add_argument('video')
    ap.add_argument('--source', default='auto', help='source language code or auto')
    ap.add_argument('--target', default='en', help='target language code: ' + ', '.join(LANGUAGES))
    ap.add_argument('--voice', default='auto',
                    choices=['auto', 'male', 'female', 'original'],
                    help='auto = match speaker gender; original = keep original audio + translated subtitles')
    ap.add_argument('--style', default=None,
                    help='voice style: male=confident/friendly/deep/casual/professional/wise, '
                         'female=warm/soothing/energetic/confident/friendly')
    ap.add_argument('--no-subtitles', action='store_true')
    ap.add_argument('--sample', action='store_true', help='only first 60 seconds')
    ap.add_argument('--job-dir', default=None)
    a = ap.parse_args()
    print(dub_video(a.video, a.source, a.target, a.voice, style=a.style,
                    subtitles=not a.no_subtitles, sample=a.sample, job_dir=a.job_dir))

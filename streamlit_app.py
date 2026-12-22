"""Streamlit Community Cloud version of the multi-language dubbing tool."""
import os, tempfile

# Download the Whisper model once (base = fits free-tier memory)
MODEL_PATH = '/tmp/faster-whisper-base'
if not os.path.exists(os.path.join(MODEL_PATH, 'model.bin')):
    from huggingface_hub import snapshot_download
    snapshot_download('Systran/faster-whisper-base', local_dir=MODEL_PATH)
os.environ['WHISPER_MODEL'] = MODEL_PATH

import streamlit as st
from dubbing_tool import dub_video, LANGUAGES, VOICE_STYLES

st.set_page_config(page_title='Dubbing Tool — Multi Language', page_icon='🎙️')
try:
    st.set_option('server.maxUploadSize', 1024)
except Exception:
    pass
st.title('🎙️ Dubbing Tool')
st.caption('Video upload karo, language choose karo, dubbed video download karo. '
           'Original language aur male/female voice auto-detect hoti hai.')

uploaded = st.file_uploader('Video file (max 1 GB)', type=['mp4', 'mov', 'mkv', 'webm', 'avi', 'm4v'])
col1, col2 = st.columns(2)
with col1:
    source = st.selectbox('Original language', ['auto'] + list(LANGUAGES),
                          format_func=lambda c: 'Auto detect' if c == 'auto' else LANGUAGES[c][0])
    voice = st.selectbox('Voice', ['auto', 'male', 'female', 'original'],
                         format_func=lambda v: {'auto': 'Auto detect (speaker jaisi)',
                                                'male': 'Male', 'female': 'Female',
                                                'original': 'Original voice (sirf subtitles)'}[v])
with col2:
    target = st.selectbox('Dubbing language', list(LANGUAGES),
                          format_func=lambda c: LANGUAGES[c][0])
    styles = [''] + sorted(set(VOICE_STYLES['male']) | set(VOICE_STYLES['female']))
    style = st.selectbox('Voice style (change)', styles,
                         format_func=lambda s: 'Default' if not s else s.title())
col3, col4 = st.columns(2)
with col3:
    mode = st.selectbox('Mode', ['sample', 'full'],
                        format_func=lambda m: 'Sample (first 60 sec)' if m == 'sample' else 'Full video')
with col4:
    subtitles = st.checkbox('Subtitles bhi lagao', value=True)

if st.button('Dub Karo ▶', type='primary', disabled=uploaded is None):
    job_dir = tempfile.mkdtemp(prefix='dubjob-')
    src_path = os.path.join(job_dir, 'upload' + os.path.splitext(uploaded.name)[1])
    with open(src_path, 'wb') as f:
        f.write(uploaded.getbuffer())
    status = st.empty()
    try:
        out = dub_video(src_path, source=source, target=target, gender=voice,
                        style=style or None, subtitles=subtitles,
                        sample=(mode == 'sample'), job_dir=job_dir,
                        progress=lambda m: status.info(m))
        status.success('Complete ✅')
        st.video(out)
        with open(out, 'rb') as f:
            st.download_button('⬇ Dubbed Video Download Karo', f,
                               file_name=os.path.basename(out), mime='video/mp4')
    except Exception as e:
        status.error(f'Error: {e}')

#!/usr/bin/env python3
"""Web UI for the multi-language dubbing tool. Run: python app.py -> http://localhost:8765"""
import os, threading, time, uuid
from flask import Flask, request, jsonify, send_file, abort
from dubbing_tool import dub_video, LANGUAGES, BASE

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 300 * 1024 * 1024  # 300 MB max upload
JOBS = {}
JOB_LOCK = threading.Lock()
ALLOWED_EXT = {'.mp4', '.mov', '.mkv', '.webm', '.avi', '.m4v'}

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dubbing Tool — Multi Language</title>
<style>
body{font-family:system-ui,sans-serif;background:#0f1115;color:#eee;margin:0;padding:24px}
.card{max-width:640px;margin:auto;background:#1a1d24;border-radius:16px;padding:28px}
h1{margin:0 0 4px;font-size:26px}.sub{color:#9aa3b2;margin-bottom:20px}
label{display:block;margin:16px 0 6px;color:#c8cfdb;font-size:14px}
select,input[type=file]{width:100%;padding:12px;border-radius:10px;border:1px solid #333a47;background:#12141a;color:#eee;box-sizing:border-box}
.row{display:flex;gap:12px}.row>div{flex:1}
.check{display:flex;align-items:center;gap:8px;margin-top:16px}
button{width:100%;margin-top:22px;padding:14px;border:0;border-radius:12px;background:#22c55e;color:#06280f;font-size:17px;font-weight:700;cursor:pointer}
button:disabled{background:#3a4152;color:#9aa3b2}
#status{margin-top:18px;white-space:pre-wrap;color:#a7f3c9;font-size:14px;min-height:20px}
a.dl{display:block;text-align:center;margin-top:14px;padding:13px;border-radius:12px;background:#2563eb;color:#fff;text-decoration:none;font-weight:700}
</style></head><body><div class="card">
<h1>🎙️ Dubbing Tool</h1><div class="sub">Video upload karo, language choose karo, dubbed video download karo.</div>
<label>Video file</label><input type="file" id="video" accept="video/*">
<div class="row"><div><label>Original language</label><select id="source">
<option value="auto">Auto detect</option>__SOURCES__</select></div>
<div><label>Dubbing language</label><select id="target">__TARGETS__</select></div></div>
<div class="row"><div><label>Voice</label><select id="voice">
<option value="auto" selected>Auto detect (speaker jaisi)</option>
<option value="male">Male</option><option value="female">Female</option>
<option value="original">Original voice (sirf subtitles translate)</option></select></div>
<div><label>Voice style (change)</label><select id="style">
<option value="">Default</option>
<option value="confident">Confident</option><option value="friendly">Friendly</option>
<option value="deep">Deep (male)</option><option value="casual">Casual (male)</option>
<option value="professional">Professional (male)</option><option value="wise">Wise (male)</option>
<option value="warm">Warm (female)</option><option value="soothing">Soothing (female)</option>
<option value="energetic">Energetic (female)</option></select></div></div>
<div class="row">
<div><label>Mode</label><select id="mode">
<option value="sample">Sample (first 60 sec)</option>
<option value="full" selected>Full video</option></select></div></div>
<label class="check"><input type="checkbox" id="subs" checked> Subtitles bhi lagao</label>
<button id="go" onclick="start()">Dub Karo ▶</button>
<div id="status"></div><div id="dl"></div>
</div><script>
async function start(){
  const f=document.getElementById('video').files[0];
  const st=document.getElementById('status'), dl=document.getElementById('dl'), btn=document.getElementById('go');
  if(!f){st.textContent='Pehle video select karo.';return}
  btn.disabled=true; dl.innerHTML=''; st.textContent='Upload ho raha hai…';
  const fd=new FormData(); fd.append('video',f);
  fd.append('source',document.getElementById('source').value);
  fd.append('target',document.getElementById('target').value);
  fd.append('voice',document.getElementById('voice').value);
  fd.append('style',document.getElementById('style').value);
  fd.append('sample',document.getElementById('mode').value==='sample'?'1':'');
  fd.append('subtitles',document.getElementById('subs').checked?'1':'');
  const r=await fetch('/dub',{method:'POST',body:fd}); const j=await r.json();
  if(!j.job){st.textContent='Error: '+(j.error||'unknown');btn.disabled=false;return}
  const timer=setInterval(async()=>{
    const s=await (await fetch('/status/'+j.job)).json();
    st.textContent=s.message||'';
    if(s.state==='done'){clearInterval(timer);btn.disabled=false;
      dl.innerHTML='<a class="dl" href="/download/'+j.job+'">⬇ Dubbed Video Download Karo</a>';}
    if(s.state==='error'){clearInterval(timer);btn.disabled=false;st.textContent='Error: '+s.message;}
  },2000);
}
</script></body></html>"""


@app.route('/')
def index():
    opts = ''.join(f'<option value="{c}">{n}</option>' for c, (n, *_rest) in LANGUAGES.items())
    return PAGE.replace('__SOURCES__', opts).replace('__TARGETS__', opts)


@app.route('/dub', methods=['POST'])
def dub():
    f = request.files.get('video')
    if not f or not f.filename:
        return jsonify(error='no video'), 400
    if os.path.splitext(f.filename)[1].lower() not in ALLOWED_EXT:
        return jsonify(error='sirf video file upload karo (mp4/mov/mkv/webm)'), 400
    if any(j['state'] == 'running' for j in JOBS.values()):
        return jsonify(error='ek video pehle se process ho rahi hai, thodi dair baad try karo'), 409
    job_id = uuid.uuid4().hex[:10]
    job_dir = os.path.join(BASE, 'jobs', job_id)
    os.makedirs(job_dir, exist_ok=True)
    src_path = os.path.join(job_dir, 'upload' + os.path.splitext(f.filename)[1])
    f.save(src_path)
    JOBS[job_id] = {'state': 'running', 'message': 'Starting…', 'file': None}

    def work():
        try:
            out = dub_video(src_path, source=request.form.get('source', 'auto'),
                            target=request.form.get('target', 'en'),
                            gender=request.form.get('voice', 'auto'), style=request.form.get('style') or None,
                            subtitles=bool(request.form.get('subtitles')),
                            sample=bool(request.form.get('sample')),
                            job_dir=job_dir,
                            progress=lambda m: JOBS[job_id].update(message=m))
            JOBS[job_id].update(state='done', message='Complete ✅', file=out)
        except Exception as e:
            JOBS[job_id].update(state='error', message=str(e))

    threading.Thread(target=work, daemon=True).start()
    return jsonify(job=job_id)


@app.route('/status/<job_id>')
def status(job_id):
    job = JOBS.get(job_id) or abort(404)
    return jsonify(state=job['state'], message=job['message'])


@app.route('/download/<job_id>')
def download(job_id):
    job = JOBS.get(job_id) or abort(404)
    if job['state'] != 'done':
        abort(409)
    return send_file(job['file'], as_attachment=True,
                     download_name=os.path.basename(job['file']))


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 8765)))

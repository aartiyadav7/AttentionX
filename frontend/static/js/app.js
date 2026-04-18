/**
 * app.js — AttentionX frontend logic
 * Upload → XHR progress → pipeline polling → clip display
 */

// ── State ─────────────────────────────────────────────────────────────────────
let currentFile  = null;
let currentJobId = null;
let pollTimer    = null;

// ── DOM refs ──────────────────────────────────────────────────────────────────
const dropZone     = document.getElementById('drop-zone');
const fileInput    = document.getElementById('file-input');
const btnUpload    = document.getElementById('btn-upload');

const fileChip     = document.getElementById('file-chip');
const fcName       = document.getElementById('fc-name');
const fcSize       = document.getElementById('fc-size');
const fcRemove     = document.getElementById('fc-remove');

const prog         = document.getElementById('prog');
const progLabel    = document.getElementById('prog-label');
const progPct      = document.getElementById('prog-pct');
const progFill     = document.getElementById('prog-fill');

const secUpload    = document.getElementById('section-upload');
const secProcess   = document.getElementById('section-processing');
const secResults   = document.getElementById('section-results');
const errorBar     = document.getElementById('error-bar');
const errorMsg     = document.getElementById('error-msg');

// Stepper
const st1 = document.getElementById('st-1');
const st2 = document.getElementById('st-2');
const st3 = document.getElementById('st-3');

// Pipeline rows
const rows = {
  transcribe: document.getElementById('pr-transcribe'),
  peaks:      document.getElementById('pr-peaks'),
  export:     document.getElementById('pr-export'),
};
const checks = {
  transcribe: document.getElementById('pc-transcribe'),
  peaks:      document.getElementById('pc-peaks'),
  export:     document.getElementById('pc-export'),
};
const statuses = {
  transcribe: document.getElementById('ps-transcribe'),
  peaks:      document.getElementById('ps-peaks'),
  export:     document.getElementById('ps-export'),
};

const procHint  = document.getElementById('proc-hint');
const clipsGrid = document.getElementById('clips-grid');
const btnRestart = document.getElementById('btn-restart');

// ── Drag & drop ───────────────────────────────────────────────────────────────
['dragenter', 'dragover'].forEach(ev =>
  dropZone.addEventListener(ev, e => { e.preventDefault(); dropZone.classList.add('over'); })
);
['dragleave', 'drop'].forEach(ev =>
  dropZone.addEventListener(ev, e => { e.preventDefault(); dropZone.classList.remove('over'); })
);
dropZone.addEventListener('drop', e => {
  const f = e.dataTransfer.files[0];
  if (f) setFile(f);
});
dropZone.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', () => { if (fileInput.files[0]) setFile(fileInput.files[0]); });

function setFile(file) {
  currentFile = file;
  dropZone.classList.add('has-file');

  fcName.textContent = file.name;
  fcSize.textContent = formatSize(file.size);
  fileChip.classList.remove('hidden');
  btnUpload.disabled = false;

  dropZone.querySelector('.dz-title').textContent = 'File selected';
  dropZone.querySelector('.dz-or').textContent    = 'Click to change';
}

fcRemove.addEventListener('click', (e) => {
  e.stopPropagation();
  clearFile();
});

function clearFile() {
  currentFile = null;
  fileInput.value = '';
  fileChip.classList.add('hidden');
  btnUpload.disabled = true;
  dropZone.classList.remove('has-file');
  dropZone.querySelector('.dz-title').textContent = 'Drag & drop here';
  dropZone.querySelector('.dz-or').innerHTML = 'or <label class="dz-browse" for="file-input">choose a file</label>';
}

function formatSize(bytes) {
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(0) + ' KB';
  return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}

// ── Upload ────────────────────────────────────────────────────────────────────
btnUpload.addEventListener('click', () => { if (currentFile) doUpload(currentFile); });

function doUpload(file) {
  btnUpload.disabled = true;
  prog.classList.remove('hidden');
  hideError();

  const fd  = new FormData();
  fd.append('file', file);

  const xhr = new XMLHttpRequest();

  xhr.upload.addEventListener('progress', e => {
    if (!e.lengthComputable) return;
    const pct = Math.round((e.loaded / e.total) * 100);
    progFill.style.width = pct + '%';
    progPct.textContent  = pct + '%';
  });

  xhr.addEventListener('load', () => {
    if (xhr.status === 200) {
      const data   = JSON.parse(xhr.responseText);
      currentJobId = data.job_id;
      progLabel.textContent = 'Upload complete — starting AI pipeline…';
      setTimeout(() => startProcessing(currentJobId), 600);
    } else {
      showError('Upload failed: ' + (JSON.parse(xhr.responseText)?.detail || xhr.statusText));
      btnUpload.disabled = false;
    }
  });

  xhr.addEventListener('error', () => {
    showError('Network error during upload. Check your connection and try again.');
    btnUpload.disabled = false;
  });

  xhr.open('POST', '/api/upload/');
  xhr.send(fd);
}

// ── Processing ────────────────────────────────────────────────────────────────
async function startProcessing(jobId) {
  setStep(2);
  secUpload.classList.add('hidden');
  secProcess.classList.remove('hidden');

  try {
    await fetch('/api/process/start', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ job_id: jobId }),
    });
  } catch (err) {
    showError('Could not start pipeline: ' + err.message);
    return;
  }

  pollTimer = setInterval(() => pollStatus(jobId), 3000);
}

async function pollStatus(jobId) {
  try {
    const res  = await fetch(`/api/process/status/${jobId}`);
    const data = await res.json();
    updatePipelineUI(data);

    if (data.status === 'done') {
      clearInterval(pollTimer);
      setTimeout(() => showResults(jobId), 800);
    } else if (data.status === 'error') {
      clearInterval(pollTimer);
      showError('Pipeline error: ' + (data.error || 'Unknown error'));
      secProcess.classList.add('hidden');
      secUpload.classList.remove('hidden');
      setStep(1);
    }
  } catch (err) {
    console.warn('Poll error:', err);
  }
}

// step → which pipeline steps are done/active/waiting
const STEP_ORDER = ['transcribing', 'detecting_peaks', 'exporting_clips'];
const STEP_KEYS  = ['transcribe',   'peaks',           'export'];
const STEP_HINTS = {
  transcribing:    'Whisper is converting speech to timestamped text…',
  detecting_peaks: 'Librosa + Gemini 1.5 Flash are ranking the best moments…',
  exporting_clips: 'MoviePy is rendering your vertical clips with captions…',
  complete:        'Done! Loading your clips…',
};

function updatePipelineUI(data) {
  const step = data.step || '';
  procHint.textContent = STEP_HINTS[step] || step;

  const idx = STEP_ORDER.indexOf(step);

  STEP_KEYS.forEach((key, i) => {
    const row    = rows[key];
    const check  = checks[key];
    const status = statuses[key];
    row.classList.remove('active', 'done');

    if (i < idx || step === 'complete') {
      row.classList.add('done');
      check.textContent  = '✓';
      status.textContent = 'done';
    } else if (i === idx) {
      row.classList.add('active');
      check.textContent  = '';
      status.textContent = 'running…';
    } else {
      check.textContent  = '';
      status.textContent = 'waiting';
    }
  });
}

// ── Results ───────────────────────────────────────────────────────────────────
async function showResults(jobId) {
  try {
    const res  = await fetch(`/api/clips/${jobId}`);
    const data = await res.json();

    setStep(3);
    secProcess.classList.add('hidden');
    secResults.classList.remove('hidden');
    clipsGrid.innerHTML = '';

    if (!data.clips || data.clips.length === 0) {
      clipsGrid.innerHTML = '<p style="color:var(--muted);grid-column:1/-1;font-size:14px">No clips were generated. Try a video with more speech.</p>';
      return;
    }

    data.clips.forEach((name, i) => {
      const seg  = data.segments?.[i] || {};
      const dur  = seg.end && seg.start ? Math.round(seg.end - seg.start) : null;
      const score = seg.loudness_score ? (seg.loudness_score * 100).toFixed(0) : null;
      clipsGrid.appendChild(buildClipCard(name, jobId, dur, score));
    });

  } catch (err) {
    showError('Failed to load clips: ' + err.message);
  }
}

function buildClipCard(name, jobId, dur, score) {
  const downloadUrl = `/api/clips/${jobId}/${name}`;
  const durStr = dur ? `${Math.floor(dur / 60)}:${String(dur % 60).padStart(2, '0')}` : '—';

  const card = document.createElement('div');
  card.className = 'clip-card';
  card.innerHTML = `
    <div class="clip-thumb">
      <button class="clip-play" onclick="previewClip('${downloadUrl}')">
        <svg width="13" height="13" viewBox="0 0 13 13" fill="none">
          <path d="M3 2.5l7 4-7 4V2.5Z" fill="currentColor"/>
        </svg>
      </button>
      <div class="clip-dur">${durStr}</div>
    </div>
    <div class="clip-meta">
      <div class="clip-name">${name}</div>
      <div class="clip-dims">1080 × 1920 · 9:16</div>
      ${score ? `<div class="clip-score">&#9650; Impact score ${score}%</div>` : ''}
      <div class="clip-actions">
        <a href="${downloadUrl}" download="${name}" class="clip-btn dl">&#8659; Save</a>
        <button class="clip-btn" onclick="previewClip('${downloadUrl}')">&#9654; Play</button>
      </div>
    </div>
  `;
  return card;
}

// ── Video preview overlay ─────────────────────────────────────────────────────
function previewClip(url) {
  document.getElementById('ax-preview')?.remove();
  const ov = document.createElement('div');
  ov.id = 'ax-preview';
  ov.style.cssText = 'position:fixed;inset:0;background:rgba(0,0,0,.75);z-index:200;display:flex;align-items:center;justify-content:center;flex-direction:column;gap:14px;padding:20px';
  ov.innerHTML = `
    <video src="${url}" controls autoplay
      style="max-height:80vh;max-width:100%;border-radius:12px;border:1px solid rgba(255,255,255,.15);box-shadow:0 20px 60px rgba(0,0,0,.5)">
    </video>
    <button onclick="document.getElementById('ax-preview').remove()"
      style="background:#fff;color:#000;border:none;padding:9px 24px;border-radius:8px;font-size:13px;font-weight:600;cursor:pointer">
      Close
    </button>
  `;
  ov.addEventListener('click', e => { if (e.target === ov) ov.remove(); });
  document.body.appendChild(ov);
}

// ── Restart ───────────────────────────────────────────────────────────────────
btnRestart.addEventListener('click', resetAll);

function resetAll() {
  clearInterval(pollTimer);
  currentFile  = null;
  currentJobId = null;

  prog.classList.add('hidden');
  progFill.style.width = '0%';
  progPct.textContent  = '0%';
  progLabel.textContent = 'Uploading…';

  clearFile();
  clipsGrid.innerHTML = '';
  hideError();

  secResults.classList.add('hidden');
  secProcess.classList.add('hidden');
  secUpload.classList.remove('hidden');
  setStep(1);

  // Reset pipeline
  STEP_KEYS.forEach(key => {
    rows[key].classList.remove('active', 'done');
    checks[key].textContent  = '';
    statuses[key].textContent = 'waiting';
  });
}

// ── Stepper ───────────────────────────────────────────────────────────────────
function setStep(n) {
  [st1, st2, st3].forEach((el, i) => {
    el.classList.remove('active', 'done');
    if (i + 1 < n)  el.classList.add('done');
    if (i + 1 === n) el.classList.add('active');
  });
}

// ── Error helpers ─────────────────────────────────────────────────────────────
function showError(msg) {
  errorMsg.textContent = msg;
  errorBar.classList.remove('hidden');
}
function hideError() {
  errorBar.classList.add('hidden');
}
'use strict';
{
  const $ = (id) => document.getElementById(id);
  const TICKS = 30, SHOW_PROCESSING_MS = 800;
  const NONE = 'No result this time';
  const FIXES = [ // [part of the problem, title, reason, what helps]
    ['Not sure', 'Not sure, please record again', 'Your pulse was not clear enough, so we don’t show a heart rate.', 'Use steady, even light on your face, keep still and don’t talk.'],
    ['Face out of view', NONE, 'Your face was out of view for too long.', 'Put the camera at eye level and keep your face inside the oval.'],
    ['too short', NONE, 'The recording was too short.', 'Stay on this page until the ring is full.'],
    ['too slow', NONE, 'The camera was too slow.', 'Close other apps that use the camera and add more light.'],
    ['', NONE, 'No clear pulse was found.', 'Try even light on your face, and keep still.'],
  ];
  let screen = '', wasRecording = false, processingUntil = 0, drawn = null;

  const send = async (name) => {
    try { await fetch('/api/' + name, { method: 'POST', headers: { 'X-FaceVitals': '1' } }); } catch { /* poll reports it */ }
  };
  const text = (id, value) => { if ($(id).textContent !== String(value)) $(id).textContent = value; };

  function pulse(beats) {
    const pts = [];
    for (let x = 0; x <= 1000; x += 4) {
      const p = (x / 1000 * beats) % 1;
      const y = Math.exp(-(((p - 0.3) / 0.11) ** 2)) + 0.38 * Math.exp(-(((p - 0.62) / 0.13) ** 2));
      pts.push(x + ' ' + (380 - 360 * y).toFixed(1));
    }
    return 'M' + pts.join('L');
  }

  // xs and ys drawn across the svg's real size, so strokes keep their width
  function line(svg, xs, ys, minSpan) {
    const w = svg.clientWidth, h = svg.clientHeight, pad = 4;
    if (xs.length < 2 || !w) return;
    let lo = Math.min(...ys), hi = Math.max(...ys);
    if (hi - lo < minSpan) { const mid = (hi + lo) / 2; lo = mid - minSpan / 2; hi = mid + minSpan / 2; }
    const x0 = xs[0], dx = xs[xs.length - 1] - x0;
    svg.firstElementChild.setAttribute('d', 'M' + xs.map((x, i) =>
      ((x - x0) / dx * w).toFixed(1) + ' ' + (h - pad - (ys[i] - lo) / (hi - lo) * (h - 2 * pad)).toFixed(1)).join('L'));
  }
  function charts() {
    if (!drawn) return;
    line($('wave'), drawn.wave_t, drawn.wave, 1e-9);
    line($('track'), drawn.track.map((_, i) => i), drawn.track, 10); // at least 10 bpm high, so small changes look small
  }

  function show(s) {
    const now = performance.now();
    if (s.state === 'recording') wasRecording = true;
    else if (wasRecording) { wasRecording = false; if (s.state !== 'ready') processingUntil = now + SHOW_PROCESSING_MS; }
    let next = s.state;
    if (next === 'processing' || (next === 'done' && now < processingUntil)) next = 'processing';
    else if (next === 'done') next = s.result ? 'result' : 'failed';
    if (s.error) next = 'failed';

    const total = Math.round(s.total);
    $('camera').hidden = s.video || !(next === 'ready' || next === 'failed');
    $('start').disabled = !(s.video || s.camera_on);
    $('preview').hidden = !(s.camera_on || (s.video && s.state === 'recording'));
    text('waiting', s.error ? 'Camera off' : s.video ? 'Recorded video' : 'Starting the camera');
    document.body.classList.toggle('mirror', !s.video);
    text('intro', s.video ? `Uses the whole ${total}-second video.`
      : `Face the camera in steady, even light. Keep still and don’t talk for ${total} seconds.`);
    const n = s.state === 'recording' ? Math.floor(s.elapsed / s.total * TICKS) : 0;
    $('ring').style.strokeDasharray = '0.62 0.38 '.repeat(n) + '0 30';
    text('left', Math.max(0, Math.ceil(s.total - s.elapsed)));
    text('hint', s.face_lost ? 'We can’t see your face. Look at the camera' : 'Keep still and don’t talk');
    $('live').hidden = !s.show_live;
    text('live', `Live ${s.live ?? '--'} bpm (not final)`);
    text('processing-note', `Using the whole ${total}-second recording.`);

    if (next === 'failed') {
      const [, title, why, fix] = FIXES.find(([key]) => s.problem.includes(key));
      text('fail-title', s.error ? 'The camera isn’t working' : title);
      text('fail-why', s.error || why);
      text('fail-fix', s.error ? 'Allow camera access for your terminal in System Settings, Privacy & Security, Camera. Then try again, or change the camera.' : fix);
      text('again', s.error ? 'Try again' : 'Record again');
      $('again').onclick = () => send(s.error ? 'retry' : 'start');
    }
    if (next === 'result') {
      text('hr', s.result.hr);
      text('from', `Final result from a ${Math.round(s.elapsed)}-second recording`);
      text('range', s.result.low === s.result.high ? `${s.result.low} bpm` : `${s.result.low} to ${s.result.high} bpm`);
      drawn = s.result;
    }
    if (next !== screen) {
      screen = document.body.dataset.screen = next;
      if (next === 'result') charts();
    }
  }

  async function poll() {
    try {
      show(await (await fetch('/api/state')).json());
    } catch {
      screen = document.body.dataset.screen = 'failed';
      $('camera').hidden = $('preview').hidden = true;
      text('waiting', 'Camera off');
      text('fail-title', 'FaceVitals has stopped');
      text('fail-why', 'The app is no longer running in the terminal.');
      text('fail-fix', 'Start it again there, then reload this page.');
      text('again', 'Reload');
      $('again').onclick = () => location.reload();
    }
    setTimeout(poll, 200);
  }

  $('bigwave').setAttribute('d', pulse(3));
  $('preview').src = '/preview';
  $('start').onclick = () => send('start');
  $('cancel').onclick = () => send('cancel');
  $('new').onclick = () => send('cancel');
  $('camera').onclick = () => send('camera');
  addEventListener('resize', charts);
  poll();
}

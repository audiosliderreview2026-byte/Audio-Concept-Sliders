(() => {
'use strict';
const $ = id => document.getElementById(id);
let data, activeCase = 0, activeClip = 0, lastEdit = null, playingKey = null, family = '';
let naturalnessCase = 0, naturalnessClip = 0, preservationCase = 0, preservationClip = 0;
const audio = new Audio();
const loadingControls=['play-main','case-previous','case-next','alpha-slider','play-naturalness','play-preservation-original','play-preservation-edit'];
loadingControls.forEach(id=>{if($(id))$(id).disabled=true;});
audio.preload = 'none';
const alpha = value => (value < 0 ? '−' : '+') + Math.abs(value).toFixed(2);
const currentCase = () => data.emotion[activeCase];
const currentClip = () => currentCase().clips[activeClip];
const originalIndex = () => currentCase().clips.findIndex(c => c.alpha === null);
const mainKey = () => `main-${activeCase}-${activeClip}`;
const taskCase = phase => data[phase][phase === 'naturalness' ? naturalnessCase : preservationCase];
const taskClip = phase => taskCase(phase).clips[phase === 'naturalness' ? naturalnessClip : preservationClip];
const original = item => item.clips.find(c => c.alpha === null);
const time = seconds => '0:' + String(Math.floor(seconds || 0)).padStart(2, '0');
function message(text) { $('error').textContent = text; $('error').hidden = false; }
function option(value, label) { const n = document.createElement('option'); n.value = value; n.textContent = label; return n; }
function fillCases(select, cases, indices) {
  select.replaceChildren();
  for (const name of data.selection.families) {
    const group = document.createElement('optgroup'); group.label = name;
    cases.forEach((item, i) => { if (item.family === name && (!indices || indices.includes(i))) group.append(option(i, item.title + ' · ' + (item.segment === 'first' ? '0–5 s' : '5–10 s'))); });
    if (group.children.length) select.append(group);
  }
}
function updatePlaying() {
  const playing = !audio.paused && !audio.ended;
  const mainPlaying = playing && playingKey === mainKey();
  $('play-main').textContent = mainPlaying ? 'Ⅱ' : '▶';
  $('play-main').setAttribute('aria-label', (mainPlaying ? 'Pause' : 'Play') + ' selected sound');
  if ($('play-naturalness')) $('play-naturalness').textContent = playing && playingKey === 'naturalness' ? 'Ⅱ Pause sound' : '▶ Listen to selected sound';
  for (const type of ['original', 'edit']) {
    const btn = $('play-preservation-' + type), isPlaying = playing && playingKey === 'preservation-' + type;
    if (!btn) continue;
    btn.classList.toggle('active', isPlaying);
    btn.querySelector('strong').textContent = (isPlaying ? 'Ⅱ ' : '▶ ') + (type === 'original' ? 'Original' : 'Edited');
    btn.setAttribute('aria-label', (isPlaying ? 'Pause ' : 'Play ') + type + ' preservation sound');
  }
}
async function toggle(clip, key) {
  $('error').hidden = true;
  if (playingKey === key && !audio.paused) { audio.pause(); return; }
  if (playingKey !== key) { audio.pause(); audio.src = clip.url; audio.currentTime = 0; playingKey = key; }
  if (audio.ended) audio.currentTime = 0;
  try { await audio.play(); } catch (error) { if (error.name !== 'AbortError') message('This sound could not be played. Please try again or check your connection.'); }
  updatePlaying();
}
function drawWave(clip) {
  const max = Math.max(...currentCase().clips.flatMap(c => c.waveform), .00001);
  $('waveform').replaceChildren(...clip.waveform.map(level => {
    const bar = document.createElement('i'); bar.style.height = Math.max(3, 40 * level / max) + 'px'; return bar;
  }));
}
function selectClip(index, continuePlaying = false) {
  const wasPlaying = !audio.paused && playingKey?.startsWith('main-');
  if (playingKey?.startsWith('main-')) audio.pause();
  activeClip = Number(index);
  if (currentClip().alpha !== null) lastEdit = activeClip;
  const clip = currentClip();
  $('alpha-slider').value = activeClip;
  $('alpha-slider').setAttribute('aria-valuetext', clip.alpha === null ? 'Original recording' : 'Alpha ' + alpha(clip.alpha));
  $('selected-label').textContent = clip.alpha === null ? 'Original recording' : 'Edited recording · α ' + alpha(clip.alpha);
  document.querySelectorAll('.clip-button').forEach((button, i) => button.setAttribute('aria-pressed', String(i === activeClip)));
  $('compare').disabled = clip.alpha === null && !Number.isInteger(lastEdit);
  $('compare').textContent = clip.alpha === null ? (Number.isInteger(lastEdit) ? 'Return to edit' : 'Original reference') : 'Compare original';
  $('play-time').textContent = '0:00 / ' + time(clip.duration);
  $('seek').max = clip.duration; $('seek').value = 0; drawWave(clip);
  const m = clip.metrics.emotion;
  $('rating-dot').hidden = clip.alpha === null || !m;
  if (clip.alpha === null) {
    $('listener-count').textContent = 'Unedited reference';
    $('rating-text').textContent = 'Select an edit to see its average emotional change.';
  } else if (!m) {
    $('listener-count').textContent = 'No matched rating';
    $('rating-text').textContent = 'This setting is available to hear, but has no matched completed-study emotion rating.';
  } else {
    const direction = m.mean < 0 ? 'calmer' : m.mean > 0 ? 'angrier' : 'unchanged';
    $('listener-count').textContent = `${m.n} rating${m.n === 1 ? ' (single rating)' : 's'}`;
    $('rating-text').textContent = m.mean === 0 ? 'No average emotional change from the paired original.' : `${Math.abs(m.mean).toFixed(1)} points ${direction} than its paired original${m.n > 1 ? ', on average' : ''}.`;
    $('rating-dot').style.left = Math.max(0, Math.min(100, 50 + m.mean / 2)) + '%';
  }
  updatePlaying();
  if (continuePlaying && wasPlaying) toggle(clip, mainKey());
}
function visibleCases() { return data.emotion.map((item, i) => !family || item.family === family ? i : -1).filter(i => i >= 0); }
function selectCase(index) {
  audio.pause(); playingKey = null; activeCase = Number(index);
  const item = currentCase(), indices = visibleCases();
  $('case-select').value = activeCase;
  $('case-position').textContent = `${indices.indexOf(activeCase) + 1} / ${indices.length}`;
  $('case-family').textContent = item.family; $('case-title').textContent = item.title; $('case-description').textContent = item.description;
  $('alpha-slider').max = item.clips.length - 1;
  $('clip-buttons').replaceChildren(...item.clips.map((clip, i) => {
    const button = document.createElement('button'); button.className = 'clip-button'; button.textContent = clip.alpha === null ? 'Original' : 'α ' + alpha(clip.alpha);
    button.setAttribute('aria-label', clip.alpha === null ? 'Select original recording' : 'Select alpha ' + String(clip.alpha));
    button.addEventListener('click', () => selectClip(i, true)); return button;
  }));
  lastEdit = null;
  selectClip(originalIndex());
}
function filterCases(value) {
  family = value;
  for (const b of $('case-tabs').children) b.setAttribute('aria-pressed', String(b.dataset.family === family));
  const indices = visibleCases(); fillCases($('case-select'), data.emotion, indices);
  selectCase(indices.includes(activeCase) ? activeCase : indices[0]);
}
function setTaskCase(phase, index) {
  const item = data[phase][Number(index)];
  if (phase === 'naturalness') naturalnessCase = Number(index); else preservationCase = Number(index);
  const select = $(phase + '-clip');
  select.replaceChildren(...item.clips.flatMap((clip, i) => phase === 'preservation' && clip.alpha === null ? [] : [option(i, clip.alpha === null ? 'Original recording' : 'Edited · α ' + alpha(clip.alpha))]));
  setTaskClip(phase, item.clips.findIndex(c => c.id === item.defaultClip));
}
function setTaskClip(phase, index) {
  if (playingKey === phase || playingKey?.startsWith(phase + '-')) { audio.pause(); playingKey = null; }
  if (phase === 'naturalness') naturalnessClip = Number(index); else preservationClip = Number(index);
  $(phase + '-clip').value = index;
  const item = taskCase(phase), clip = taskClip(phase);
  $(phase + '-caption').textContent = `${item.family} · ${item.title} · ${clip.alpha === null ? 'original' : 'α ' + alpha(clip.alpha)} · ${item.segment === 'first' ? '0–5 s' : '5–10 s'}`;
  const ids = phase === 'naturalness' ? ['natural-rating', 'artifact-rating'] : ['ground-rating', 'walker-rating', 'background-rating'];
  ids.forEach(id => $(id).value = 50);
  updatePlaying();
}
$('play-main').addEventListener('click', () => toggle(currentClip(), mainKey()));
$('alpha-slider').addEventListener('input', event => selectClip(event.target.value, true));
$('compare').addEventListener('click', () => selectClip(activeClip === originalIndex() ? lastEdit : originalIndex(), true));
$('seek').addEventListener('input', event => { if (playingKey === mainKey() && Number.isFinite(audio.duration)) audio.currentTime = Number(event.target.value); });
$('case-select').addEventListener('change', e => selectCase(e.target.value));
for (const [id, change] of [['case-previous', -1], ['case-next', 1]]) $(id).addEventListener('click', () => { const indices = visibleCases(); selectCase(indices[(indices.indexOf(activeCase) + change + indices.length) % indices.length]); });
$('play-naturalness')?.addEventListener('click', () => toggle(taskClip('naturalness'), 'naturalness'));
for (const phase of ['naturalness', 'preservation']) {
  $(phase + '-case')?.addEventListener('change', e => setTaskCase(phase, e.target.value));
  $(phase + '-clip')?.addEventListener('change', e => setTaskClip(phase, e.target.value));
}
for (const type of ['original', 'edit']) $('play-preservation-' + type)?.addEventListener('click', () => toggle(type === 'original' ? original(taskCase('preservation')) : taskClip('preservation'), 'preservation-' + type));
audio.addEventListener('timeupdate', () => {
  if (playingKey !== mainKey()) return;
  const progress = audio.currentTime / currentClip().duration;
  $('play-time').textContent = `${time(audio.currentTime)} / ${time(currentClip().duration)}`;
  $('seek').value = audio.currentTime;
  [...$('waveform').children].forEach((bar, index) => bar.classList.toggle('played', index / 100 < progress));
});
audio.addEventListener('play', () => window.dispatchEvent(new CustomEvent('listening-audio', { detail: 'showcase' })));
window.addEventListener('listening-audio', e => { if (e.detail !== 'showcase') audio.pause(); });
['play', 'pause', 'ended'].forEach(event => audio.addEventListener(event, updatePlaying));
audio.addEventListener('error', () => { if (playingKey) message('Audio unavailable. Please reload the page or check your connection.'); });
document.addEventListener('visibilitychange', () => { if (document.hidden) audio.pause(); });
fetch('samples.json').then(response => { if (!response.ok) throw new Error('Manifest missing'); return response.json(); }).then(manifest => {
  data = manifest;
  for (const phase of ['emotion', 'naturalness', 'preservation']) data[phase].forEach(item => item.clips = item.clips.map(id => data.recordings[id]));
  $('case-tabs').replaceChildren(...['', ...data.selection.families].map(name => {
    const button = document.createElement('button'); button.className = 'case-tab'; button.dataset.family = name; button.textContent = name || 'All 16 recordings';
    button.addEventListener('click', () => filterCases(name)); return button;
  }));
  loadingControls.forEach(id=>{if($(id))$(id).disabled=false;});
  filterCases('');
  for (const phase of ['naturalness', 'preservation']) { if (!$(phase + '-case')) continue; fillCases($(phase + '-case'), data[phase]); setTaskCase(phase, 0); }
  const source = original(data.emotion[0]).waveform, max = Math.max(...source, .00001);
  $('hero-wave')?.replaceChildren(...source.filter((_, i) => i % 2 === 0).map((value, index) => { const bar = document.createElement('i'); bar.style.height = Math.max(5, value / max * 105) + 'px'; bar.style.opacity = .5 + .5 * index / 50; return bar; }));
}).catch(() => message('The listening examples could not be loaded. Please reload this page.'));
})();

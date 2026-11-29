'use strict';
const $ = id => document.getElementById(id);
let data, activeCase = 0, activeClip = 2, lastEdit = 3, playingKey = null;
const audio = new Audio();
audio.preload = 'metadata';
const alpha = value => (value < 0 ? '−' : '+') + Math.abs(value).toFixed(2);
const currentCase = () => data.cases[activeCase];
const currentClip = () => currentCase().clips[activeClip];
const originalIndex = () => currentCase().clips.findIndex(c => c.alpha === null);
const mainKey = () => `main-${activeCase}-${activeClip}`;
const time = seconds => '0:' + String(Math.floor(seconds || 0)).padStart(2, '0');
function message(text) { $('error').textContent = text; $('error').hidden = false; }
function resetTaskRatings() { ['natural-rating', 'artifact-rating'].forEach(id => $(id).value = 50); }
function updatePlaying() {
  const playing = !audio.paused && !audio.ended;
  const mainPlaying = playing && playingKey === mainKey();
  $('play-main').textContent = mainPlaying ? 'Ⅱ' : '▶';
  $('play-main').setAttribute('aria-label', (mainPlaying ? 'Pause' : 'Play') + ' selected sound');
  $('play-naturalness').textContent = playing && playingKey === 'naturalness' ? 'Ⅱ Pause edited sound' : '▶ Listen to an edited sound';
  for (const type of ['original', 'edit']) {
    const btn = $('play-preservation-' + type), isPlaying = playing && playingKey === 'preservation-' + type;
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
  const max = Math.max(...currentCase().clips.flatMap(c => c.waveform));
  $('waveform').replaceChildren(...clip.waveform.map(level => {
    const bar = document.createElement('i'); bar.style.height = Math.max(3, 40 * level / max) + 'px'; return bar;
  }));
}
function selectClip(index, continuePlaying = false) {
  const wasPlaying = !audio.paused && playingKey?.startsWith('main-');
  audio.pause(); activeClip = Number(index);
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
  $('rating-dot').hidden = clip.alpha === null;
  if (clip.alpha === null) {
    $('listener-count').textContent = 'Reference in each rated pair';
    $('rating-text').textContent = 'Select an edit to see its average emotional change.';
  } else {
    const direction = clip.meanShift < 0 ? 'calmer' : 'angrier';
    $('listener-count').textContent = `n = ${clip.n} listeners`;
    $('rating-text').textContent = `${Math.abs(clip.meanShift).toFixed(1)} points ${direction}, on average, than its paired original.`;
    $('rating-dot').style.left = Math.max(0, Math.min(100, 50 + clip.meanShift / 2)) + '%';
  }
  updatePlaying();
  if (continuePlaying && wasPlaying) toggle(clip, mainKey());
}
function selectCase(index) {
  audio.pause(); playingKey = null; activeCase = index;
  const item = currentCase();
  $('deck').setAttribute('aria-labelledby', 'case-tab-' + index);
  document.querySelectorAll('.case-tab').forEach((button, i) => {button.setAttribute('aria-selected', String(i === index));button.tabIndex = i === index ? 0 : -1;});
  $('family').textContent = item.family; $('case-title').textContent = item.title; $('case-description').textContent = item.description;
  $('alpha-slider').max = item.clips.length - 1;
  $('clip-buttons').replaceChildren(...item.clips.map((clip, i) => {
    const button = document.createElement('button'); button.className = 'clip-button'; button.textContent = clip.alpha === null ? 'Original' : 'α ' + alpha(clip.alpha);
    button.addEventListener('click', () => selectClip(i, true)); return button;
  }));
  // Each discrete stop is explicitly labelled with its actual coefficient.
  const firstEdit = item.clips.findIndex(c => c.alpha > 0);
  lastEdit = null;
  selectClip(originalIndex());
  $('naturalness-caption').textContent = `${item.title} · α ${alpha(item.clips[firstEdit].alpha)}`;
  resetTaskRatings();
}
$('play-main').addEventListener('click', () => toggle(currentClip(), mainKey()));
$('alpha-slider').addEventListener('input', event => selectClip(event.target.value, true));
$('compare').addEventListener('click', () => selectClip(activeClip === originalIndex() ? lastEdit : originalIndex(), true));
$('seek').addEventListener('input', event => { if (playingKey === mainKey() && Number.isFinite(audio.duration)) audio.currentTime = Number(event.target.value); });
$('play-naturalness').addEventListener('click', () => { const clip = currentCase().clips.find(c => c.alpha > 0); toggle(clip, 'naturalness'); });
for (const type of ['original', 'edit']) $('play-preservation-' + type).addEventListener('click', () => toggle(data.preservation[type], 'preservation-' + type));
audio.addEventListener('timeupdate', () => {
  if (playingKey !== mainKey()) return;
  const progress = audio.currentTime / currentClip().duration;
  $('play-time').textContent = `${time(audio.currentTime)} / ${time(currentClip().duration)}`;
  $('seek').value = audio.currentTime;
  [...$('waveform').children].forEach((bar, index) => bar.classList.toggle('played', index / 100 < progress));
});
['play', 'pause', 'ended'].forEach(event => audio.addEventListener(event, updatePlaying));
audio.addEventListener('error', () => { if (playingKey) message('Audio unavailable. Please reload the page or check your connection.'); });
document.addEventListener('visibilitychange', () => { if (document.hidden) audio.pause(); });
fetch('samples.json').then(response => { if (!response.ok) throw new Error('Manifest missing'); return response.json(); }).then(manifest => {
  data = manifest;
  $('case-tabs').replaceChildren(...data.cases.map((item, index) => {
    const tab = document.createElement('button');tab.className = 'case-tab';tab.id = 'case-tab-' + index;tab.setAttribute('role', 'tab');tab.setAttribute('aria-controls', 'deck');tab.textContent = item.title;
    tab.addEventListener('click', () => selectCase(index));
    tab.addEventListener('keydown', event => {
      let next = index;
      if (event.key === 'ArrowRight') next = (index + 1) % data.cases.length;
      else if (event.key === 'ArrowLeft') next = (index - 1 + data.cases.length) % data.cases.length;
      else if (event.key === 'Home') next = 0;
      else if (event.key === 'End') next = data.cases.length - 1;
      else return;
      event.preventDefault();selectCase(next);$('case-tab-' + next).focus();
    });return tab;
  }));
  selectCase(0);
  const source = data.cases[0].clips[originalIndex()].waveform;
  const max = Math.max(...source);
  $('hero-wave').replaceChildren(...source.filter((_, i) => i % 2 === 0).map((value, index) => { const bar = document.createElement('i'); bar.style.height = Math.max(5, value / max * 105) + 'px';bar.style.opacity = .5 + .5 * index / 50;return bar; }));
  $('preservation-caption').textContent = `Youtube with background · α ${alpha(data.preservation.alpha)}`;
}).catch(() => message('The listening examples could not be loaded. Please reload this page.'));

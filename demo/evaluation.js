(() => {
'use strict';
const $ = id => document.getElementById(id), phase = Number(document.body.dataset.phase);
const section = {1:'naturalness',2:'emotion',3:'preservation'}[phase];
let cases=[], activeCase=0, activeClip=0, playingRole=null;
const audio=new Audio(); audio.preload='none';
for(const r of ['A','B'])if($('study-play-'+r))$('study-play-'+r).disabled=true;
const fmt=n=>(n<0?'−':'+')+Math.abs(n).toFixed(2);
function resetAnswers(){document.querySelectorAll('fieldset.choice-group').forEach(g=>{g.querySelectorAll('input').forEach((n,i,list)=>n.checked=i===list.length-1);});document.querySelectorAll('input[type=range]').forEach(n=>{n.value=50;});gate();readout();}
function selected(name){return document.querySelector(`input[name="${name}"]:checked`)?.value;}
function gate(){
 const audible=phase===1?selected('heard')!=='0':selected('heard-A')==='1'&&selected('heard-B')==='1';
 $('conditional-ratings').hidden=!audible;$('gate-note').hidden=audible;
 $('gate-note').textContent=phase===1?'In the study, no ratings are collected when nothing is heard.':phase===2?'In the study, emotional ratings require hearing both sounds.':'In the study, ground and walker comparisons require plausible footsteps in both sounds.';
 if(phase===3)$('question-environment').hidden=selected('background-A')!=='1'||selected('background-B')!=='1';
}
function readout(){if(phase===2)for(const r of ['A','B'])$('emotion-readout-'+r).textContent='Sound '+r+': '+$('emotion-'+r).value;}
function sync(){for(const role of ['A','B']){const button=$('study-play-'+role);if(!button)continue;const playing=playingRole===role&&!audio.paused&&!audio.ended;button.classList.toggle('active',playing);if(phase===1)button.textContent=playing?'Pause sound':'Listen to the sound';else button.querySelector('strong').textContent=playing?'Pause':'Listen';}}
function original(){return cases[activeCase].clips.find(c=>c.alpha===null);}
function setVersion(index){audio.pause();playingRole=null;activeClip=Number(index);$('study-version').value=index;const item=cases[activeCase],clip=item.clips[activeClip];$('study-caption').textContent=item.family+' · '+item.title+' · '+(item.segment==='first'?'0–5 s':'5–10 s')+' · '+(clip.alpha===null?'Original recording':'α '+fmt(clip.alpha));resetAnswers();sync();}
function setCase(index){activeCase=Number(index);const item=cases[activeCase];$('study-source').value=index;$('study-version').replaceChildren(...item.clips.flatMap((clip,i)=>{if(phase!==1&&clip.alpha===null)return [];const option=document.createElement('option');option.value=i;option.textContent=clip.alpha===null?'Original recording':'α '+fmt(clip.alpha);return [option];}));setVersion(item.clips.findIndex(c=>c.id===item.defaultClip));}
async function play(role){$('study-error').hidden=true;const clip=phase===1||role==='B'?cases[activeCase].clips[activeClip]:original();if(playingRole===role&&!audio.paused){audio.pause();return;}if(playingRole!==role){audio.pause();audio.src=clip.url;playingRole=role;}if(audio.ended)audio.currentTime=0;try{await audio.play();}catch(e){if(e.name!=='AbortError')error('Audio could not be played. Please try again.');}sync();}
function error(text){$('study-error').hidden=false;$('study-error').textContent=text;}
$('study-source').addEventListener('change',e=>setCase(e.target.value));$('study-version').addEventListener('change',e=>setVersion(e.target.value));
for(const r of ['A','B'])$('study-play-'+r)?.addEventListener('click',()=>play(r));
for(const input of document.querySelectorAll('input[type=radio]'))input.addEventListener('change',gate);
for(const input of document.querySelectorAll('.emotion-range'))input.addEventListener('input',readout);
$('reset-demo').addEventListener('click',resetAnswers);
for(const event of ['play','pause','ended'])audio.addEventListener(event,sync);
audio.addEventListener('error',()=>{if(playingRole)error('Audio unavailable. Check your connection and try again.');});
document.addEventListener('visibilitychange',()=>{if(document.hidden)audio.pause();});
fetch('samples.json').then(r=>{if(!r.ok)throw Error('Missing examples');return r.json();}).then(data=>{cases=data[section];for(const item of cases)item.clips=item.clips.map(id=>data.recordings[id]);for(const name of data.selection.families){const group=document.createElement('optgroup');group.label=name;cases.forEach((item,i)=>{if(item.family===name){const option=document.createElement('option');option.value=i;option.textContent=item.title+' · '+(item.segment==='first'?'0–5 s':'5–10 s');group.append(option);}});$('study-source').append(group);}setCase(0);for(const r of ['A','B'])if($('study-play-'+r))$('study-play-'+r).disabled=false;}).catch(()=>error('The examples could not be loaded. Please reload the page.'));
})();

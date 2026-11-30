(() => {
'use strict';
const el = id => document.getElementById(id);
const player = el('browser-audio');
let catalog=[], byId=new Map(), kind='edits', page=0, filtered=[], currentId=null;
const size=12;
const isPrompt=k=>k==='training'||k==='generated';
const titles={edits:'Slider edits',originals:'Study originals',training:'Slider training data',turchet:'Turchet grid',generated:'Prompt generation'};
const descriptions={edits:'Browse moderate-alpha outputs from the learned slider. Listen to an edit, then compare it with its matched original.',originals:'The unedited study recordings, including isolated YouTube signals, full scenes and Walker2 sources.',training:'Prompt-edited calm and angry examples used as training data, plus neutral training originals. These are inputs to training, not learned-slider outputs.',turchet:'The rebuilt 8 × 8 grid for six sources, with two five-second excerpts per setting. PK controls event intensity; H2H is the interval between steps.'};
descriptions.generated='All 160 seeds for the 20 adjective + footsteps prompts, plus neutral footsteps controls. These are independent prompt generations, not edits of a shared recording.';
const fmtAlpha=n=>(n<0?'−':'+')+Math.abs(n).toFixed(2);
function node(tag,cls,text){const n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined)n.textContent=text;return n;}
function metric(item,key){
 if(key==='preservation'){
  const vals=['ground','walker','background'].map(k=>item.metrics[k]).filter(Boolean);
  return vals.length?{mean:vals.reduce((s,v)=>s+v.mean,0)/vals.length,n:Math.min(...vals.map(v=>v.n))}:null;
 }
 if(key==='emotion'){
  const v=item.metrics.emotion;if(!v)return null;
  return {mean:item.alpha===undefined?Math.abs(v.mean):Math.sign(item.alpha)*v.mean,n:v.n};
 }
 return item.metrics[key]||null;
}
function scoring(){let value=el('sort').value;if(value==='best')value=kind==='edits'||kind==='turchet'?'emotion':kind==='originals'?'naturalness':'source';return value;}
function rank(item,key){
 if(key==='source')return [0,0];if(key==='alpha')return [item.alpha===undefined?0:1,-(item.alpha||0)];
 if(key==='rated'){const n=Math.max(0,...Object.values(item.metrics).map(v=>v.n));return [n>0?1:0,n];}
 const m=metric(item,key);return m?[m.n>=2?2:1,m.mean]:[0,-Infinity];
}
function fillSelect(id,values,formatter=x=>x){const s=el(id),prior=s.value;while(s.options.length>1)s.remove(1);for(const value of values){const option=document.createElement('option');option.value=value;option.textContent=formatter(value);s.append(option);}if(values.map(String).includes(prior))s.value=prior;}
function updateFilters(){
 const set=catalog.filter(i=>i.kind===kind);
 fillSelect('family',[...new Set(set.map(i=>i.family))].sort());updateSources();
 fillSelect('adjective',[...new Set(set.map(i=>i.adjective).filter(Boolean))].sort(),x=>x[0].toUpperCase()+x.slice(1));
 fillSelect('pk',[...new Set(set.map(i=>i.pk).filter(x=>x!==undefined))].sort((a,b)=>a-b),x=>x.toFixed(2));
 fillSelect('h2h',[...new Set(set.map(i=>i.h2h).filter(x=>x!==undefined))].sort((a,b)=>a-b),x=>x.toFixed(2)+' ms');
 for(const id of ['alpha-filter','direction-filter'])el(id).hidden=kind!=='edits';
 el('adjective-filter').hidden=!isPrompt(kind);for(const id of ['pk-filter','h2h-filter'])el(id).hidden=kind!=='turchet';
}
function updateGridSettings(){const set=catalog.filter(i=>i.kind==='turchet'&&(!el('source').value||i.source===el('source').value));fillSelect('pk',[...new Set(set.map(i=>i.pk))].sort((a,b)=>a-b),x=>x.toFixed(2));fillSelect('h2h',[...new Set(set.map(i=>i.h2h))].sort((a,b)=>a-b),x=>x.toFixed(2)+' ms');}
function updateSources(){const fam=el('family').value;const set=catalog.filter(i=>i.kind===kind&&(!fam||i.family===fam));const names=new Map(set.map(i=>[i.source,i.title]));fillSelect('source',[...names.keys()].sort((a,b)=>names.get(a).localeCompare(names.get(b))),key=>names.get(key));}
function updateNote(){const key=scoring();let text;
 if(isPrompt(kind))text='Prompt datasets have no perceptual-study ratings. Both use identical Opus listening-preview encoding with no added level normalization; lossless WAV downloads remain available in the research release.';
 else if(key==='source'||key==='alpha')text=key==='source'?'Ordered by source. Use the filters to explore related recordings.':'Ordered by the actual alpha coefficient, from negative to positive.';
 else if(key==='rated')text='Sounds with more listening-study ratings appear first. Missing ratings are not treated as zero.';
 else {const name={emotion:kind==='turchet'?'largest absolute mean emotion change from the grid-center reference':'largest mean emotion change in the intended alpha direction',naturalness:'highest mean naturalness rating',preservation:'highest mean of available ground, walker and background preservation scores'}[key];text=`Ranked by ${name}. Clips with two or more ratings come first, then single-rating clips, then unrated clips. These are descriptive rankings with limited support, not proof of an optimal setting.`;}
 el('rank-note').textContent=text;
}
function refresh(){
 page=0;const q=el('search').value.trim().toLowerCase(),fam=el('family').value,source=el('source').value;
 filtered=catalog.filter(i=>i.kind===kind&&(!fam||i.family===fam)&&(!source||i.source===source)&&(!q||[i.source,i.title,i.family,i.adjective,i.role,i.studyPath].filter(Boolean).join(' ').toLowerCase().includes(q))
 &&(kind!=='edits'||(Math.abs(i.alpha)<=Number(el('alpha-limit').value)&&(!el('direction').value||(el('direction').value==='negative'?i.alpha<0:i.alpha>0))))
 &&(!isPrompt(kind)||!el('adjective').value||i.adjective===el('adjective').value)
 &&(kind!=='turchet'||((!el('pk').value||i.pk===Number(el('pk').value))&&(!el('h2h').value||i.h2h===Number(el('h2h').value))))
 &&(!el('rated-only').checked||Object.values(i.metrics).some(v=>v.n>0)));
 const key=scoring();filtered.sort((a,b)=>{const x=rank(a,key),y=rank(b,key);return y[0]-x[0]||(y[1]===x[1]?0:y[1]-x[1])||a.title.localeCompare(b.title)||((a.alpha||0)-(b.alpha||0))||a.id.localeCompare(b.id);});
 updateNote();render();
}
function textDetail(i){if(i.kind==='generated')return `${i.adjective} · generated seed ${i.source} · ${i.duration.toFixed(0)} s`;if(i.kind==='training')return `${i.role==='neutral'?(i.kind==='generated'?'Neutral prompt generation':'Neutral training original'):i.adjective+' · '+i.role+' training input'} · ${i.duration.toFixed(0)} s`;if(i.kind==='turchet')return `PK ${i.pk.toFixed(2)} · H2H ${i.h2h.toFixed(2)} ms`;return `${i.alpha===undefined?'Original': 'α '+fmtAlpha(i.alpha)} · ${i.segment==='first'?'0–5 s':'5–10 s'}`;}
function stats(i){const box=node('div','sound-stats');let n=0;for(const [key,title] of [['emotion','Emotion change'],['naturalness','Naturalness'],['artefacts','Artefacts'],['ground','Same ground'],['walker','Same walker'],['background','Same background']]){
 const m=i.metrics[key];if(!m)continue;const line=node('div');const value=(key==='emotion'?(m.mean>=0?'+':'−'):'')+Math.abs(m.mean).toFixed(1);line.append(node('strong','',`${title}: ${value}`),document.createTextNode(` · ${m.n} rating${m.n===1?'':'s'}${m.n===1?' (single rating)':''}`));box.append(line);n++;
 }if(!n)box.textContent=isPrompt(i.kind)?'Prompt dataset · not rated in the study':'No matched study ratings available';return box;}
function card(i){const c=node('article','sound-card');c.dataset.id=i.id;if(i.id===currentId)c.classList.add('active');c.append(node('p','eyebrow',i.family));const title=isPrompt(i.kind)?(i.role==='neutral'?(i.kind==='generated'?'Neutral prompt generation':'Neutral training original'):i.adjective[0].toUpperCase()+i.adjective.slice(1)+' footsteps'):i.title;c.append(node('h3','',title));c.append(node('p','sound-meta',isPrompt(i.kind)?(i.kind==='generated'?'Seed: ':'Source: ')+i.source:i.kind==='edits'?(i.segment==='first'?'0–5 s':'5–10 s'):textDetail(i)));if(isPrompt(i.kind))c.append(node('p','sound-meta',textDetail(i)));if(i.kind==='edits')c.append(node('span','sound-pill'+(i.alpha>0?' positive':''),'α '+fmtAlpha(i.alpha)));c.append(stats(i));const actions=node('div','sound-actions');const play=node('button','listen-button',currentId===i.id&&!player.paused?'Ⅱ Pause':'▶ Listen');play.addEventListener('click',()=>playItem(i));actions.append(play);
 if(i.referenceId&&byId.has(i.referenceId)){const ref=node('button','','Original');ref.setAttribute('aria-label','Play matched original for '+title);ref.addEventListener('click',()=>playItem(byId.get(i.referenceId)));actions.append(ref);}
 const link=node('a','','Audio file');link.href=i.url;link.setAttribute('download','');link.setAttribute('aria-label','Download '+(isPrompt(i.kind)?'audio preview':'lossless audio')+' for '+title);actions.append(link);c.append(actions);return c;}
function render(){const pages=Math.max(1,Math.ceil(filtered.length/size));page=Math.max(0,Math.min(page,pages-1));const set=filtered.slice(page*size,(page+1)*size);el('results').replaceChildren(...set.map(card));if(!set.length)el('results').append(node('p','empty-results','No sounds match these filters. Try a wider range or reset the filters.'));el('results').setAttribute('aria-busy','false');el('results-count').textContent=`${filtered.length.toLocaleString()} sounds${filtered.length?' · showing '+(page*size+1)+'–'+Math.min((page+1)*size,filtered.length):''}`;el('page-label').textContent=`Page ${page+1} of ${pages}`;el('previous').disabled=page===0;el('next').disabled=page>=pages-1;}
async function playItem(i){
 el('library-error').hidden=true;el('library-player').hidden=false;
 if(currentId===i.id&&!player.paused){player.pause();return;}
 if(currentId!==i.id){player.pause();currentId=i.id;player.src=i.url;}
 el('now-title').textContent=isPrompt(i.kind)?(i.role==='neutral'?(i.kind==='generated'?'Neutral footsteps prompt':'Neutral training original'):i.adjective+' footsteps')+' · '+i.source:i.title;
 el('now-detail').textContent=i.family+' · '+textDetail(i);
 try{await player.play();}catch(e){if(e.name!=='AbortError')showError('This audio could not be played. Please try again or check your connection.');}syncPlayback();
}
function syncPlayback(){for(const card of document.querySelectorAll('.sound-card')){const active=card.dataset.id===currentId;card.classList.toggle('active',active);card.querySelector('.listen-button').textContent=active&&!player.paused?'Ⅱ Pause':'▶ Listen';}}
function showError(text){el('library-error').textContent=text;el('library-error').hidden=false;}
function selectKind(value){kind=value;for(const b of document.querySelectorAll('[data-kind]')){b.setAttribute('aria-selected',String(b.dataset.kind===kind));b.tabIndex=b.dataset.kind===kind?0:-1;}el('collection-title').textContent=titles[kind];el('collection-description').textContent=descriptions[kind];HTMLFormElement.prototype.reset.call(el('filters'));el('rated-only').checked=false;el('rated-only').disabled=isPrompt(kind);el('sort').disabled=isPrompt(kind);if(isPrompt(kind))el('sort').value='source';updateFilters();refresh();const url=new URL(location.href);url.searchParams.set('collection',kind);history.replaceState(null,'',url);}
for(const b of document.querySelectorAll('[data-kind]')){b.addEventListener('click',()=>selectKind(b.dataset.kind));b.addEventListener('keydown',e=>{const order=Object.keys(titles),index=order.indexOf(kind);let next;if(e.key==='ArrowRight')next=order[(index+1)%order.length];else if(e.key==='ArrowLeft')next=order[(index+order.length-1)%order.length];else return;e.preventDefault();selectKind(next);document.querySelector(`[data-kind="${next}"]`).focus();});}
let timer;el('search').addEventListener('input',()=>{clearTimeout(timer);timer=setTimeout(refresh,120);});el('family').addEventListener('change',()=>{el('source').value='';updateSources();refresh();});
el('source').addEventListener('change',()=>{if(kind==='turchet')updateGridSettings();});
for(const id of ['source','alpha-limit','direction','adjective','pk','h2h','sort','rated-only'])el(id).addEventListener('change',refresh);
el('reset').addEventListener('click',()=>{HTMLFormElement.prototype.reset.call(el('filters'));el('rated-only').checked=false;updateFilters();refresh();});
for(const [id,change] of [['previous',-1],['next',1]])el(id).addEventListener('click',()=>{page+=change;render();el('results-count').scrollIntoView({block:'start',behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'instant':'smooth'});});
el('close-player').addEventListener('click',()=>{player.pause();player.removeAttribute('src');player.load();currentId=null;el('library-player').hidden=true;render();});
player.addEventListener('play',()=>window.dispatchEvent(new CustomEvent('listening-audio',{detail:'library'})));
window.addEventListener('listening-audio',e=>{if(e.detail!=='library')player.pause();});
for(const type of ['play','pause','ended'])player.addEventListener(type,()=>{if(catalog.length)syncPlayback();});
player.addEventListener('error',()=>{if(currentId)showError('Audio unavailable. Please reload or choose another sound.');});
document.addEventListener('visibilitychange',()=>{if(document.hidden)player.pause();});
fetch('library.json').then(r=>{if(!r.ok)throw Error('Missing library');return r.json();}).then(data=>{catalog=data.items;byId=new Map(catalog.map(i=>[i.id,i]));for(const type of Object.keys(titles))el('count-'+type).textContent=(data.counts[type]||0).toLocaleString();const requested=new URL(location.href).searchParams.get('collection');selectKind(titles[requested]?requested:'edits');}).catch(()=>{showError('The sound library could not be loaded. Please reload this page.');el('results').setAttribute('aria-busy','false');});

})();

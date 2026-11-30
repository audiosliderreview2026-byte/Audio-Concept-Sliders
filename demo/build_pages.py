"""Build the seven standalone listening entry points from shared website assets."""
from pathlib import Path
import html
import json

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
LINKS = [('slider.html','Slider effect'),('phase1.html','Phase 1 · Naturalness'),
         ('phase2.html','Phase 2 · Emotion'),('phase3.html','Phase 3 · Preservation'),
         ('editing.html','Prompt editing'),('generation.html','Prompt generation'),('library.html','Complete library')]


def nav():
    links = ''.join(f'<a href="{url}">{label}</a>' for url,label in LINKS)
    return '<header class="nav"><a class="brand" href="index.html"><span class="brand-icon" aria-hidden="true">▥</span> Audio Concept Sliders</a><nav aria-label="Main navigation"><details class="link-menu"><summary>Explore the demos</summary><div>'+links+'</div></details><a href="https://github.com/audiosliderreview2026-byte/Audio-Concept-Sliders">Code & data</a></nav></header>'


def page(title, content, script, attrs=''):
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="description" content="{html.escape(title)} — Audio Concept Sliders research listening examples."><title>{title} — Audio Concept Sliders</title><link rel="stylesheet" href="style.css"><link rel="stylesheet" href="pages.css"></head><body {attrs}>{nav()}<main class="focused-main">{content}</main><footer><a href="index.html" class="brand">All listening demos</a><span>Research illustrations · no responses collected</span></footer><script src="{script}" defer></script></body></html>\n'''


def radio(name, legend, labels):
    return '<fieldset class="choice-group"><legend>'+legend+'</legend>'+''.join(f'<label><input type="radio" name="{name}" value="{n}"'+(' checked' if n==len(labels)-1 else '')+f'> {label}</label>' for n,label in enumerate(labels))+'</fieldset>'


def scale(q):
    return f'''<div class="study-question" id="question-{q['key']}"><label for="rating-{q['key']}">{q['text']}</label><div class="range-wrap"><input type="range" id="rating-{q['key']}" min="0" max="100" value="50"><span class="middle-tick"></span></div><div class="scale-labels"><span>{q['left']}</span><span>{q.get('middle','')}</span><span>{q['right']}</span></div></div>'''


def make_evaluation(number):
    titles={1:'Does it still sound natural?',2:'Did the emotion change?',3:'What stays recognizable?'}
    descriptions={1:'One sound at a time. Listeners distinguish a natural-sounding event from recording artefacts, independently of whether the sound contains footsteps.',2:'Two sounds, one emotional scale. Listeners place both the original and its transformation between calm and angry, allowing us to measure the emotional change.',3:'Two sounds, several kinds of continuity. Listeners compare the apparent ground, walker and background after the emotional transformation.'}
    phase={1:'Plausibility',2:'Emotional expression',3:'Preservation'}[number]
    count={1:234,2:190,3:180}[number]
    intro=f'''<section class="focused-heading"><p class="eyebrow">Perceptual evaluation · Phase {number} · {phase}</p><h1>{titles[number]}</h1><p class="intro">{descriptions[number]}</p><div class="procedure"><span>Choose an example</span><span>Listen {'to one clip' if number==1 else 'to A and B'}</span><span>Try the questions</span></div></section>'''
    selectors='<div class="evaluation-picker"><label for="study-source">Recording<select id="study-source"></select></label><label for="study-version">'+('Version' if number==1 else 'Edited version')+'<select id="study-version"></select></label></div><p id="study-caption" class="sample-caption"></p>'
    players='<button class="mini-play" id="study-play-A">Listen to the sound</button>' if number==1 else '<div class="study-pair"><button id="study-play-A"><span>Sound A</span><strong>Listen</strong></button><button id="study-play-B"><span>Sound B</span><strong>Listen</strong></button></div>'
    questions=json.loads((REPO/f'app/static/js/questions_phase{number}.json').read_text())
    if number==1:
        q=questions[0]
        survey=radio('heard',q['text'],[q['left'],q['answer2'],q['answer3']])+'<div id="conditional-ratings">'+''.join(map(scale,questions[1:]))+'</div>'
    elif number==2:
        survey='<div class="paired-choices">'+''.join(radio('heard-'+role, 'Sound '+role+': Did you hear anything?', ['No, I didn’t hear anything','Yes, I heard something']) for role in ['A','B'])+'</div>'
        survey+='''<div id="conditional-ratings" class="emotion-question"><h2>How did sound A feel compared to sound B?</h2><p>Please place both sounds on the emotional scale below.</p><div class="dual-emotion"><div class="dual-track"></div><input id="emotion-A" class="emotion-range emotion-A" type="range" min="0" max="100" value="50" aria-label="Sound A emotional rating"><input id="emotion-B" class="emotion-range emotion-B" type="range" min="0" max="100" value="50" aria-label="Sound B emotional rating"></div><div class="scale-labels emotion-extremes"><span>Calm<br>Relaxed<br>Quiet</span><span>Neutral</span><span>Angry<br>Aggressive<br>Violent</span></div><p class="emotion-readout"><span id="emotion-readout-A">Sound A: 50</span><span id="emotion-readout-B">Sound B: 50</span></p></div>'''
    else:
        yes='The sound plausibly includes footsteps';no='I didn’t hear anything at all or I heard something, but there were clearly no footsteps'
        survey='<div class="paired-choices">'+''.join(radio('heard-'+r,'Sound '+r+': Did you hear footsteps?',[no,yes]) for r in ['A','B'])+'</div><div id="conditional-ratings">'+''.join(map(scale,questions[:2]))
        survey+='<div class="paired-choices background-choices">'+''.join(radio('background-'+r,'Sound '+r+': Was there a background (for example, voices, music and other ambient sounds)?',['No','Yes']) for r in ['A','B'])+'</div>'+scale(questions[2])+'</div>'
    content=intro+'<section class="evaluation-panel">'+selectors+players+'<p class="trial-note">Listen carefully before answering. Replay is available in this demonstration.</p>'+survey+'<p id="gate-note" class="gate-note" hidden></p><button id="reset-demo" class="text-button">Reset illustrative answers</button></section>'
    content+=f'''<section class="method-panel"><h2>How this works in the study</h2><p>Participants first complete calibration and practice, then {count} main trials, with separate attention checks and a final repeated trial. Two-minute breaks are planned after about 12 minutes of trials.</p><p>The study uses five-second clips, played once with no replay. Here you may replay and explore freely; no responses are saved. In paired tasks, the study balances the A/B order. This illustration consistently puts the original in A and the edit in B so their provenance stays clear.</p><p>{'If nothing is heard, the two ratings are omitted. Naturalness is still rated when something is heard without recognizable footsteps.' if number==1 else 'Emotion ratings are omitted if either sound is inaudible.' if number==2 else 'Ground and walker judgments require plausible footsteps in both sounds. Background similarity additionally requires a reported background in both.'}</p><a href="library.html">Explore the full recording library</a></section><p id="study-error" class="page-error" role="alert" hidden></p>'''
    (ROOT/f'phase{number}.html').write_text(page('Phase '+str(number)+' · '+phase, content, 'evaluation.js', f'data-phase="{number}"'))


def make_prompts(method):
    editing=method=='editing'
    title='One recording. Twenty expressions.' if editing else 'Twenty prompts. Many random seeds.'
    desc='Start with a neutral recording and listen to its prompt-edited versions. Changing the adjective changes the requested expression while retaining a common starting sound.' if editing else 'AudioLDM2 generates a new recording for each adjective + “footsteps” prompt and random seed. Listen across prompts and seeds: how much changes in the rhythm, apparent walk and texture?'
    counterpart='generation' if editing else 'editing'
    content=f'''<section class="focused-heading"><p class="eyebrow">Prompt-based {'audio editing · Slider training data' if editing else 'audio generation · AudioLDM2'}</p><h1>{title}</h1><p class="intro">{desc}</p><div class="comparison-links"><a class="comparison-tab {'selected' if editing else ''}" href="editing.html">Prompt editing</a><a class="comparison-tab {'selected' if not editing else ''}" href="generation.html">Prompt generation</a></div></section>
<section class="prompt-workbench"><div class="prompt-controls"><label for="prompt-source">{'Original source' if editing else 'Random seed'}<select id="prompt-source"></select></label><label for="prompt-order">Browse in order<select id="prompt-order"><option value="footsteps">Footstep alignment first</option><option value="id">{'Source ID' if editing else 'Seed number'}</option></select></label><div class="prompt-paging"><button id="prompt-previous">Previous</button><span id="prompt-position" aria-live="polite"></span><button id="prompt-next">Next</button><button id="prompt-random">Random</button></div></div><div class="source-banner"><div><p class="eyebrow">{'Shared original' if editing else 'Independent generations'}</p><h2 id="prompt-source-title">Loading recordings…</h2><p id="prompt-source-note"></p></div>{'<button id="prompt-original" class="primary-link">Listen to the original</button>' if editing else ''}</div><p class="prompt-listen-guide">{'Listen for recognizable footsteps and changes in expression, cadence and impact character. Then switch sources to hear different starting walks.' if editing else 'Listen first to Maniacal and Tranquil, then compare more prompts. Is the walk different, or mainly its sound texture? A shared seed does not make these the same original recording.'}</p><div class="prompt-grid" id="prompt-grid" aria-busy="true"></div><div class="prompt-neutral" id="prompt-neutral"></div></section>
<details class="method-panel"><summary>About these datasets and their presentation</summary><p id="prompt-counts"></p><p>The edited corpus was filtered before these comparisons; the generated corpus varies random seeds. These are different populations, so listening illustrates their behavior rather than establishing a controlled causal comparison.</p><p id="prompt-order-note"></p><p>CLAP alignment to “footsteps” is only a browsing heuristic, not a validated realism score. No source, seed or adjective is excluded by that ordering. Maniacal and Tranquil are placed first on both pages; the other adjectives follow alphabetically.</p><p id="prompt-audio-note"></p><p>These prompt-based edits are training inputs, not outputs of the learned alpha slider. <a href="slider.html">Explore the learned slider separately.</a></p><a id="prompt-download" href="https://github.com/audiosliderreview2026-byte/Audio-Concept-Sliders/releases/tag/research-snapshot-2026-11-29">Download the lossless research datasets</a></details><section class="next-comparison"><h2>Keep the comparison open.</h2><p>Use the same listening layout for the other pipeline, or explore all recording collections.</p><a class="primary-link" href="{counterpart}.html">Listen to prompt {counterpart}</a><a href="library.html">Complete sound library</a></section><div id="prompt-player" class="prompt-player" hidden><div><strong id="prompt-now"></strong><span id="prompt-detail"></span></div><audio id="prompt-audio" controls preload="none" aria-label="Prompt dataset player"></audio><button id="prompt-close" aria-label="Close audio player">×</button></div><p id="prompt-error" class="page-error" role="alert" hidden></p>'''
    (ROOT/f'{method}.html').write_text(page('Prompt '+method, content, 'prompts.js', f'data-method="{method}"'))


def main():
    index=(ROOT/'index.html').read_text()
    section=index[index.index('<section id="listen"'):index.index('<section id="evaluation"')]
    section=section.replace('<h2>One original. Many expressions.</h2>','<h1>One original.<br><span>Many expressions.</span></h1>')
    section=section.replace('class="listening section"','class="listening"')
    (ROOT/'slider.html').write_text(page('The slider effect', section+'<p id="error" role="alert" hidden></p>', 'demo.js'))
    for phase in [1,2,3]:make_evaluation(phase)
    for method in ['editing','generation']:make_prompts(method)
    print('Built dedicated slider, three evaluation and two prompt-dataset pages; library.html is the seventh route.')


if __name__=='__main__':
    main()

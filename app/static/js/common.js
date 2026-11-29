/// ==========================================================
// EXPERIMENT STIMULUS CONFIGURATION
// ==========================================================
//
// CENTRAL CONFIGURATION.
//
// Folder probabilities:
//   - used by Phase 1 directly
//   - renormalized over the eligible folders in Phases 2/3
//
// "originals" is already declared for future use but has
// probability 0 for now.
//
// Sampling is WITH replacement.
// ==========================================================

const STIMULUS_CONFIG = {

  probabilities: {
    baseline : 0.20,
    train    : 0.40,
    test     : 0.40,
    originals: 0.00,
  },

  // Deliberate Phase-1 test/retest observations.
  repeatedStimuliPerParticipant: 3,

  // Calibration is NOT affected by this limit.
  maxAudioDurationSeconds: 5,
};


const PHASE_STIMULUS_CONFIG = {

  phase1: {
    allowedCategories: [
      'baseline',
      'train',
      'test',
    ],
  },

  phase2: {
    allowedCategories: [
      'baseline',
      'test',
    ],
  },

  phase3: {
    allowedCategories: [
      'train',
      'test',
    ],
  },

};


// ==========================================================
// GENERAL HELPERS
// ==========================================================

function randomChoice(array) {

  if (!Array.isArray(array) || array.length === 0) {
    throw new Error(
      'Cannot choose from an empty array.'
    );
  }

  return array[
    Math.floor(Math.random() * array.length)
  ];
}


function sampleWeightedCategory(
  stimulusPools,
  allowedCategories,
  minimumPoolSize = 1
) {

  const available =
    allowedCategories
      .map(category => [
        category,
        STIMULUS_CONFIG.probabilities[category] ?? 0,
      ])
      .filter(
        ([category, weight]) =>
          weight > 0 &&
          Array.isArray(stimulusPools[category]) &&
          stimulusPools[category].length >= minimumPoolSize
      );


  if (available.length === 0) {
    throw new Error(
      'No eligible stimulus category contains enough WAV files.'
    );
  }


  const totalWeight =
    available.reduce(
      (sum, [, weight]) => sum + weight,
      0
    );


  let r =
    Math.random() * totalWeight;


  for (const [category, weight] of available) {

    r -= weight;

    if (r <= 0) {
      return category;
    }
  }


  return available[available.length - 1][0];
}


// ==========================================================
// SINGLE-STIMULUS SAMPLING — PHASE 1
// ==========================================================

function sampleSoundFromPool(
  pool,
  previousAudioPath = null
) {

  if (!Array.isArray(pool) || pool.length === 0) {
    throw new Error(
      'Cannot sample from an empty stimulus pool.'
    );
  }


  let candidates = pool;


  // Do not play the exact same WAV twice in a row.
  if (
    previousAudioPath !== null &&
    pool.length > 1
  ) {

    candidates =
      pool.filter(
        stimulus =>
          stimulus.audioPath !== previousAudioPath
      );
  }


  return randomChoice(candidates);
}


// ----------------------------------------------------------
// Generates a Phase-1 plan.
//
// The requested number of deliberate repetitions is included
// INSIDE numberOfTrials.
//
// Example:
//   numberOfTrials = 61
//   repeatedStimuliPerParticipant = 3
//
// gives:
//   58 independently sampled trials
//   + 3 deliberate repeats
//   = 61 trials total.
//
// repeatOfTrialIndex identifies deliberate test/retest items.
// ----------------------------------------------------------

function generateStimulusPlan(
  stimulusPools,
  numberOfTrials,
  allowedCategories =
    PHASE_STIMULUS_CONFIG.phase1.allowedCategories
) {

  const repeatCount =
    Math.min(
      STIMULUS_CONFIG.repeatedStimuliPerParticipant,
      Math.max(0, numberOfTrials - 1)
    );


  const originalCount =
    numberOfTrials - repeatCount;


  const originals = [];

  let previousAudioPath = null;


  for (
    let i = 0;
    i < originalCount;
    i++
  ) {

    const category =
      sampleWeightedCategory(
        stimulusPools,
        allowedCategories,
        1
      );


    const stimulus =
      sampleSoundFromPool(
        stimulusPools[category],
        previousAudioPath
      );


    originals.push({
      soundId:
        stimulus.soundId,

      soundType:
        stimulus.soundType,

      audioPath:
        stimulus.audioPath,

      repeatOfTrialIndex:
        null,
    });


    previousAudioPath =
      stimulus.audioPath;
  }


  // --------------------------------------------------------
  // Choose deliberate repeat sources.
  //
  // Prefer different source trials when possible.
  // --------------------------------------------------------

  const sourceIndexes =
    shuffle(
      Array.from(
        { length: originals.length },
        (_, index) => index
      )
    ).slice(
      0,
      Math.min(
        repeatCount,
        originals.length
      )
    );


  const items =
    originals.map(
      (stimulus, sourceIndex) => ({
        ...stimulus,
        _repeatSourceIndex: sourceIndex,
      })
    );


  sourceIndexes.forEach(
    sourceIndex => {

      const source =
        originals[sourceIndex];


      items.push({
        soundId:
          source.soundId,

        soundType:
          source.soundType,

        audioPath:
          source.audioPath,

        repeatOfTrialIndex:
          sourceIndex,

        _repeatSourceIndex:
          sourceIndex,
      });
    }
  );


  // --------------------------------------------------------
  // Shuffle, while preventing identical consecutive WAVs.
  // --------------------------------------------------------

  let shuffled =
    shuffle(items);


  for (
    let i = 1;
    i < shuffled.length;
    i++
  ) {

    if (
      shuffled[i].audioPath ===
      shuffled[i - 1].audioPath
    ) {

      const swapIndex =
        shuffled.findIndex(
          (candidate, candidateIndex) =>
            candidateIndex > i &&
            candidate.audioPath !==
              shuffled[i - 1].audioPath
        );


      if (swapIndex !== -1) {

        [
          shuffled[i],
          shuffled[swapIndex],
        ] = [
          shuffled[swapIndex],
          shuffled[i],
        ];
      }
    }
  }


  // --------------------------------------------------------
  // After shuffling, translate repeatOfTrialIndex so it
  // refers to the FINAL persistent trial index.
  // --------------------------------------------------------

  const finalIndexOfSource =
    new Map();


  shuffled.forEach(
    (item, finalIndex) => {

      if (
        item.repeatOfTrialIndex === null
      ) {

        finalIndexOfSource.set(
          item._repeatSourceIndex,
          finalIndex
        );
      }
    }
  );


  return shuffled.map(
    (item, trialIndex) => ({

      trialIndex,

      soundId:
        item.soundId,

      soundType:
        item.soundType,

      audioPath:
        item.audioPath,

      repeatOfTrialIndex:
        item.repeatOfTrialIndex === null
          ? null
          : finalIndexOfSource.get(
              item._repeatSourceIndex
            ),
    })
  );
}


// ==========================================================
// PAIR SAMPLING — PHASES 2 / 3
// ==========================================================
//
// For now:
//   Phase 2 -> baseline OR test
//   Phase 3 -> train OR test
//
// A and B are always sampled from the SAME folder.
// A and B are always different WAVs.
//
// This representation deliberately keeps soundA and soundB
// independent. Later Phase 3 can therefore easily use:
//
//   soundA = originals/<id>.wav
//   soundB = test/<corresponding-id>.wav
//
// without changing the database/timeline architecture.
// ==========================================================

function sampleSoundPairFromPool(pool) {

  if (
    !Array.isArray(pool) ||
    pool.length < 2
  ) {

    throw new Error(
      'At least two WAV files are required to create a pair.'
    );
  }


  const soundA =
    randomChoice(pool);


  const candidatesB =
    pool.filter(
      stimulus =>
        stimulus.audioPath !== soundA.audioPath
    );


  const soundB =
    randomChoice(candidatesB);


  return [
    soundA,
    soundB,
  ];
}


function generatePairStimulusPlan(
  stimulusPools,
  numberOfTrials,
  allowedCategories
) {

  const plan = [];


  for (
    let trialIndex = 0;
    trialIndex < numberOfTrials;
    trialIndex++
  ) {

    const category =
      sampleWeightedCategory(
        stimulusPools,
        allowedCategories,
        2
      );


    const [soundA, soundB] =
      sampleSoundPairFromPool(
        stimulusPools[category]
      );


    plan.push({

      trialIndex,

      pairType:
        'same-folder',

      soundType:
        category,

      soundA: {
        soundId:
          soundA.soundId,

        soundType:
          soundA.soundType,

        audioPath:
          soundA.audioPath,
      },

      soundB: {
        soundId:
          soundB.soundId,

        soundType:
          soundB.soundType,

        audioPath:
          soundB.audioPath,
      },
    });
  }


  return plan;
}

// ----------------------------------------------------------
// Select a category using the global configured weights,
// restricted to the categories allowed for this phase.
// ----------------------------------------------------------

function sampleStimulusCategoryFromAllowed(
  stimulusPools,
  allowedCategories
) {

  const available =
    allowedCategories
      .map(category => [
        category,
        STIMULUS_CONFIG.probabilities[category] ?? 0
      ])
      .filter(
        ([category, weight]) =>
          weight > 0 &&
          Array.isArray(stimulusPools[category]) &&
          stimulusPools[category].length >= 2
      );


  if (available.length === 0) {
    throw new Error(
      'No allowed stimulus category contains at least two WAV files.'
    );
  }


  const totalWeight =
    available.reduce(
      (sum, [, weight]) =>
        sum + weight,
      0
    );


  let r =
    Math.random() * totalWeight;


  for (const [category, weight] of available) {

    r -= weight;

    if (r <= 0) {
      return category;
    }
  }


  return available[
    available.length - 1
  ][0];
}


// ----------------------------------------------------------
// Uniformly sample two DIFFERENT WAV files from one pool.
// ----------------------------------------------------------

function sampleSoundPairFromPool(pool) {

  if (
    !Array.isArray(pool) ||
    pool.length < 2
  ) {
    throw new Error(
      'At least two WAV files are required to create a pair.'
    );
  }


  const indexA =
    Math.floor(
      Math.random() * pool.length
    );


  let indexB =
    Math.floor(
      Math.random() * pool.length
    );


  while (indexB === indexA) {

    indexB =
      Math.floor(
        Math.random() * pool.length
      );
  }


  return [
    pool[indexA],
    pool[indexB],
  ];
}


// ----------------------------------------------------------
// Generate a complete plan of A/B pairs.
//
// - Folder is sampled according to STIMULUS_CONFIG.
// - Only allowedCategories can be selected.
// - A and B always belong to the SAME folder.
// - A and B are always different WAVs.
// - Sampling across trials is WITH replacement.
// ----------------------------------------------------------

function generatePairStimulusPlan(
  stimulusPools,
  numberOfTrials,
  allowedCategories
) {

  const plan = [];


  for (
    let trialIndex = 0;
    trialIndex < numberOfTrials;
    trialIndex++
  ) {

    const category =
      sampleStimulusCategoryFromAllowed(
        stimulusPools,
        allowedCategories
      );


    const [soundA, soundB] =
      sampleSoundPairFromPool(
        stimulusPools[category]
      );


    plan.push({

      trialIndex,

      soundType:
        category,

      soundA: {
        soundId:
          soundA.soundId,

        audioPath:
          soundA.audioPath,
      },

      soundB: {
        soundId:
          soundB.soundId,

        audioPath:
          soundB.audioPath,
      },
    });
  }


  return plan;
}



// ==========================================================
// SERVER / DATABASE
// ==========================================================

async function saveTrialToServer({
  phase,
  trialKey,
  trialIndex = null,
  section,
  soundId = null,
  training = false,
  payload = {},
}) {

  if (!window.PROLIFIC_ID) {
    throw new Error('Missing prolificID');
  }

  const dataToSend = {
    prolificID : window.PROLIFIC_ID,
    phase      : String(phase),
    trial_key  : trialKey,
    trial_index: trialIndex,
    section    : section,
    sound_id   : soundId,
    training   : training,
    session_token: window.STUDY_SESSION_TOKEN,
    trial_ticket: studyTrialTickets[trialKey],
    submission_id: crypto.randomUUID(),
    payload    : { ...payload, ...prolificStudyMetadata(), userID: window.ASSIGNED_USER_ID },
  };

  console.log(
    '[DB] Saving trial:',
    dataToSend
  );

  const response = await durableStudyPost(
    '/api/save-trial',
    {
      method: 'POST',

      headers: {
        'Content-Type': 'application/json',
      },

      body: JSON.stringify(
        dataToSend
      ),
    }
  );

  const responseText =
    await response.text();

  if (!response.ok) {

    console.error(
      '[DB] Server error:',
      response.status,
      responseText
    );

    throw new Error(
      `Could not save trial: HTTP ${response.status}`
    );
  }

  let result;

  try {
    result =
      JSON.parse(responseText);
  } catch {
    result =
      responseText;
  }

  console.log(
    '[DB] Trial saved successfully:',
    result
  );

  return result;
}


// ==========================================================
// LOAD COMPLETED TRIALS
// ==========================================================

async function loadCompletedTrials(phase) {

  if (!window.PROLIFIC_ID) {
    throw new Error('Missing prolificID');
  }

  const url =
    `/api/progress?prolificID=${encodeURIComponent(window.PROLIFIC_ID)}` +
    `&phase=${encodeURIComponent(String(phase))}`;

  const response = await fetch(
    url,
    {
      cache: 'no-store',
      headers: { 'X-Study-Token': window.STUDY_SESSION_TOKEN || '' },
    }
  );

  if (!response.ok) {
    throw new Error(
      `Could not load progress: HTTP ${response.status}`
    );
  }

  const data =
    await response.json();

  return data.completed;
}


// ==========================================================
// PERSISTENT PHASE SESSION
// ==========================================================

async function loadPhaseSession(phase) {

  if (!window.PROLIFIC_ID) {
    throw new Error('Missing prolificID');
  }

  const url =
    `/api/session?prolificID=${encodeURIComponent(window.PROLIFIC_ID)}` +
    `&phase=${encodeURIComponent(String(phase))}`;

  const response = await fetch(
    url,
    {
      cache: 'no-store',
      headers: { 'X-Study-Token': window.STUDY_SESSION_TOKEN || '' },
    }
  );

  if (!response.ok) {
    throw new Error(
      `Could not load phase session: HTTP ${response.status}`
    );
  }

  return await response.json();
}


async function createPhaseSession(
  phase,
  trialOrder
) {

  if (!window.PROLIFIC_ID) {
    throw new Error('Missing prolificID');
  }

  const response = await fetch(
    '/api/session',
    {
      method: 'POST',

      headers: {
        'Content-Type': 'application/json',
      },

      body: JSON.stringify({
        prolificID: window.PROLIFIC_ID,
        phase      : String(phase),
        trial_order: trialOrder,
        session_token: window.STUDY_SESSION_TOKEN,
      }),
    }
  );

  if (!response.ok) {
    throw new Error(
      `Could not create phase session: HTTP ${response.status}`
    );
  }

  return await response.json();
}


// ==========================================================
// COMPLETED-TRIAL HELPERS
// ==========================================================

function completedTrialKeySet(completed) {

  return new Set(
    (completed || []).map(
      row => row.trial_key
    )
  );
}


// ==========================================================
// STABLE TRIAL KEYS
// ==========================================================
//
// IMPORTANT:
//
// trialIndex is now the identity of an experimental unit.
//
// This allows the same WAV, or even the same A/B pair,
// to occur several times without colliding in SQLite.
// ==========================================================

function experimentalTrialKey(
  section,
  trialIndex
) {

  if (section === 'consistency') return 'consistency|final|ratings';
  return [
    section,
    String(trialIndex),
    'ratings',
  ].join('|');
}


function stimulusTrialKey(
  stimulus,
  section
) {

  return experimentalTrialKey(
    section,
    stimulus.trialIndex
  );
}


function pairTrialKey(
  pair,
  section
) {

  return experimentalTrialKey(
    section,
    pair.trialIndex
  );
}


// ==========================================================
// EXPERIMENT PROGRESS COUNTER
// ==========================================================
//
// This counter represents completed MAIN experimental units,
// not jsPsych timeline nodes.
//
// Calibration and training therefore do not increment it.
// ==========================================================

let experimentProgress = {
  completed: 0,
  total    : 0,
};


function setExperimentProgress(
  completed,
  total
) {

  experimentProgress.completed =
    completed;

  experimentProgress.total =
    total;

  updateExperimentProgressDisplay();


  // Synchronize the visual progress bar.
  if (
    typeof jsPsych !== 'undefined' &&
    jsPsych.progressBar &&
    total > 0
  ) {

    const proportion =
      Math.max(
        0,
        Math.min(
          1,
          completed / total
        )
      );

    jsPsych.progressBar.progress =
      proportion;
  }
}


let assignedMainTrialKeys = new Set();
let confirmedMainTrialKeys = new Set();

function confirmMainTrial(job) {
  if (job.url !== '/api/save-trial') return;
  const response = JSON.parse(job.options.body);
  const key = response.trial_key;
  if (response.prolificID !== window.PROLIFIC_ID || response.phase !== window.EXPERIMENT_PHASE ||
      !['test', 'turchet_retest'].includes(response.section) || !assignedMainTrialKeys.has(key) ||
      confirmedMainTrialKeys.has(key)) return;

  confirmedMainTrialKeys.add(key);
  setExperimentProgress(confirmedMainTrialKeys.size, assignedMainTrialKeys.size);
}

let experimentStageLabel = null;
function setStudyStage(label = null) {
  experimentStageLabel = label;
  updateExperimentProgressDisplay();
}
function updateExperimentProgressDisplay() {

  let counter =
    document.getElementById(
      'experiment-progress-counter'
    );

  if (!counter) {

    counter =
      document.createElement('div');

    counter.id =
      'experiment-progress-counter';

    // Place it next to the jsPsych progress bar.
    counter.style.cssText = [
      'position:fixed',
      'top:8px',
      'right:18px',
      'z-index:10000',
      'font-size:14px',
      'font-weight:600',
      'line-height:20px',
      'padding:2px 7px',
      'background:rgba(255,255,255,0.9)',
      'border-radius:4px',
    ].join(';');

    document.body.appendChild(
      counter
    );
  }

  counter.textContent =
    experimentStageLabel || `${experimentProgress.completed} / ${experimentProgress.total}`;
}


// ==========================================================
// FLASK STATIC PATH HELPERS
// ==========================================================

function resolveAudioPath(path) {

  if (!path) {
    return path;
  }


  // --------------------------------------------------------
  // Already a correct Flask static URL.
  // --------------------------------------------------------

  if (
    path.startsWith('/static/')
  ) {

    return path;
  }


  // --------------------------------------------------------
  // Python pathlib paths stored in phase2_trial_orders.json
  //
  // Example:
  //
  //   static/stimulis/stimulis_first_half/...
  //
  // becomes:
  //
  //   /static/stimulis/stimulis_first_half/...
  // --------------------------------------------------------

  if (
    path.startsWith('static/')
  ) {

    return '/' + path;
  }


  // --------------------------------------------------------
  // Old dataset structure — retained for Phase 1 / Phase 3
  // compatibility.
  // --------------------------------------------------------

  if (
    path.startsWith(
      'assets/audio/testing_samples/'
    )
  ) {

    return path.replace(
      'assets/audio/testing_samples/',
      '/static/stimulis/test/'
    );
  }


  if (
    path.startsWith(
      'assets/audio/training_samples/'
    )
  ) {

    return path.replace(
      'assets/audio/training_samples/',
      '/static/stimulis/train/'
    );
  }


  if (
    path.startsWith(
      'assets/audio/baseline_samples/'
    )
  ) {

    return path.replace(
      'assets/audio/baseline_samples/',
      '/static/stimulis/baseline/'
    );
  }


  console.warn(
    'Unrecognized audio path:',
    path
  );


  return path;
}


// ==========================================================
// CSV EXPORT
// ==========================================================

function resultsToCsv(jsPsych) {

  return jsPsych.data
    .get()
    .filter({
      step    : 'ratings',
      training: false,
    })
    .ignore('training')
    .ignore('response')
    .ignore('trial_type')
    .ignore('plugin_version')
    .ignore('internal_node_id')
    .csv();
}


function downloadCsv(
  csv,
  filename
) {

  const blob =
    new Blob(
      [csv],
      {
        type: 'text/csv',
      }
    );

  const a =
    document.createElement('a');

  a.href =
    URL.createObjectURL(blob);

  a.download =
    filename;

  document.body.appendChild(a);

  a.click();

  document.body.removeChild(a);

  URL.revokeObjectURL(a.href);
}


// ==========================================================
// DEVELOPMENT CSV BUTTON
// ==========================================================

function addPartialDownloadButton(
  jsPsych,
  downloadFilename
) {

  const btn =
    document.createElement('button');

  btn.textContent =
    'Download partial results';

  btn.style.cssText =
    'position:fixed;bottom:14px;right:14px;z-index:9999;padding:9px 16px;' +
    'font-size:12.5px;background:#1e508c;color:#fff;border:none;border-radius:8px;' +
    'cursor:pointer;opacity:.85;box-shadow:0 1px 6px rgba(0,0,0,.25);';

  btn.addEventListener(
    'mouseenter',
    () => {
      btn.style.opacity = '1';
    }
  );

  btn.addEventListener(
    'mouseleave',
    () => {
      btn.style.opacity = '.85';
    }
  );

  btn.addEventListener(
    'click',
    () => {

      downloadCsv(
        resultsToCsv(jsPsych),
        'partial_' + downloadFilename
      );
    }
  );

  document.body.appendChild(
    btn
  );
}


// ==========================================================
// INITIALIZE JSPsych
// ==========================================================

const PROLIFIC_COMPLETION_LINKS = {
  phase1: 'https://app.prolific.com/submissions/complete?cc=CRHUBZUT',
  phase2: 'https://app.prolific.com/submissions/complete?cc=C1LRTT2Q',
  phase3: 'https://app.prolific.com/submissions/complete?cc=C1LNIL39',
};

function renderStudyCompletion(target) {
  const completionLink = PROLIFIC_COMPLETION_LINKS[window.EXPERIMENT_PHASE];
  target.innerHTML = `
            <div
              style="
                text-align:center;
                padding:120px 20px;
              "
            >
              <h2 style="color:#1e508c">
                Thank you for your participation!
              </h2>

              <p>
                Your responses have been saved.
              </p>
              ${completionLink ? `<p><a class="jspsych-btn" href="${completionLink}"><strong>Click here</strong> to validate your participation to this study with prolific</a></p>` : ''}
            </div>
          `;
}

function makeJsPsych(
  downloadFilename
) {

  let finished = false;

  const jsPsych =
    initJsPsych({

      show_progress_bar: true,

      auto_update_progress_bar: false,

      on_data_update(data) {
        if (window.STUDY_COMPLETION_PREVIEW || !window.ASSIGNED_USER_ID) return;
        durableStudyPost('/api/event', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ event_id: crypto.randomUUID(),
            prolificID: window.PROLIFIC_ID, userID: window.ASSIGNED_USER_ID,
            phase: window.EXPERIMENT_PHASE, client_time: new Date().toISOString(), payload: { ...data, ...prolificStudyMetadata() } }),
        }).catch(showSavingStatus);
      },
      async on_finish() {
        if (window.STUDY_COMPLETION_PREVIEW) {
          finished = true;
          if (window.EXPERIMENT_PHASE === 'phase2' && ['intensity', 'edit-intensity'].includes(window.PROLIFIC_ID)) {
            jsPsych.getDisplayElement().innerHTML = '<div class="screen"><h2>Intensity preview complete</h2><p>Refresh this page to listen again.</p></div>';
          } else {
            renderStudyCompletion(jsPsych.getDisplayElement());
          }
          return;
        }
        await waitForStudySaves();
        finished = true;
        if (window.TURCHET_RETEST) {
          jsPsych.getDisplayElement().innerHTML = '<div class="screen"><h2>Turchet retest complete</h2><p>Your responses have been saved.</p></div>';
          return;
        }

        // Keep the local CSV download as a temporary
        // development safety net.
        downloadCsv(
          resultsToCsv(jsPsych),
          downloadFilename
        );

        renderStudyCompletion(jsPsych.getDisplayElement());
      },
    });


  window.addEventListener(
    'beforeunload',
    event => {

      if (finished || window.STUDY_COMPLETION_PREVIEW) {
        return;
      }

      event.preventDefault();

      event.returnValue = '';
    }
  );


  // Development only:
  //
  // addPartialDownloadButton(
  //   jsPsych,
  //   downloadFilename
  // );


  return jsPsych;
}


// ==========================================================
// GENERIC LISTENING SCREEN
// ==========================================================

function listenHtml({ role = null } = {}) {
  return `<div class="listen-wrap">${role ? `<div class="sound-role">${role}</div>` : ''}<div class="listen-hint">Listen carefully before continuing.</div></div>`;
}

// ==========================================================
// GENERIC LISTENING TRIAL
// ==========================================================

function buildListenTrial({
  audioPath,
  choices,
  prompt,
  data,
}) {

  return {
    type:
      jsPsychAudioButtonResponse,

    // Pass the original WAV to the player at its native level.
    stimulus:
      audioPath,

    choices:
      choices,

    prompt:
      prompt,

    // Every experimental sound is presented for at most
    // five seconds.
    //
    // If the WAV is shorter, its natural duration is used.
    // If it is longer, playback stops after five seconds.
    stimulus_duration:
      STIMULUS_CONFIG.maxAudioDurationSeconds * 1000,

    // The participant cannot continue while the sound
    // presentation is still running.
    response_allowed_while_playing:
      false,

    data:
      data,
  };
}


// ==========================================================
// AUDIO CALIBRATION
// ==========================================================
//
// During calibration ONLY, participants may replay sounds.
//
// Calibration answers are stored in the database.
//
// completedKeys allows a returning participant to skip
// calibration questions that have already been answered.
// ==========================================================

function buildCalibrationTrials(completedKeys, calibrationAudio) {
  let replay = null;
  const stop = () => { if (replay) { replay.pause(); replay.currentTime = 0; replay = null; } };
  const save = (key, payload) => saveTrialToServer({
    phase: window.EXPERIMENT_PHASE, trialKey: `calibration|${key}`,
    section: 'calibration', training: false, payload,
  }).catch(error => console.error('Calibration save failed:', error));
  const volume = {
    type: jsPsychHtmlButtonResponse,
    stimulus: `<div class="screen"><h2>Audio Calibration</h2>
      <p>As a reminder, you should wear <strong>headphones or earphones</strong> and be in a <strong>quiet environment</strong>.</p>
      <p>Listen to all four sounds below. Use your device volume control to find a <strong>comfortable listening level</strong> for all four.</p>
      <p>The first three sounds are loud examples. Set your volume so they are comfortable, then check that you can still hear the quieter fourth sound at that same setting. You may replay these sounds while adjusting your volume.</p>
      <div class="calibration-samples">${calibrationAudio.map((path, i) => `<button type="button" class="jspsych-btn calibration-sample" data-index="${i}">▶ Play sound ${i + 1}</button>`).join('')}</div>
      <p id="calibration-play-status" role="status">Listen to each sound before answering.</p>
      <p><strong>How would you describe the current volume?</strong></p></div>`,
    choices: ['Too quiet', 'Comfortable', 'Too loud'],
    data: { step: 'calibration', calibration_test: 'volume', audio_paths: calibrationAudio, instructions_version: '2026-11-13' },
    on_load() {
      setStudyStage('Calibration 1 / 2');
      const heard = new Set();
      const answers = [...document.querySelectorAll('#jspsych-html-button-response-btngroup button')];
      const plays = [...document.querySelectorAll('.calibration-sample')];
      const status = document.getElementById('calibration-play-status');
      answers.forEach(button => button.disabled = true);
      plays.forEach(button => button.addEventListener('click', () => {
        stop();
        const index = Number(button.dataset.index);
        plays.forEach(item => item.disabled = true);
        answers.forEach(item => item.disabled = true);
        status.textContent = `Playing sound ${index + 1}…`;
        const audio = replay = new Audio(calibrationAudio[index]);
        audio.volume = 1;
        const failed = () => {
          stop(); plays.forEach(item => item.disabled = false);
          status.textContent = 'Audio could not play. Please try again.';
        };
        audio.addEventListener('error', failed, { once: true });
        audio.addEventListener('ended', () => {
          heard.add(index); replay = null;
          button.textContent = `↻ Replay sound ${index + 1} ✓`;
          plays.forEach(item => item.disabled = false);
          answers.forEach(item => item.disabled = heard.size !== calibrationAudio.length);
          status.textContent = heard.size === calibrationAudio.length ? 'All four sounds played. You may answer or replay a sound.' : `${heard.size} / ${calibrationAudio.length} sounds played.`;
        }, { once: true });
        audio.play().catch(failed);
      }));
    },
    on_finish(data) {
      stop(); data.answer = ['too_quiet', 'comfortable', 'too_loud'][data.response];
      data.acceptable_volume = data.response === 1;
    },
  };
  const volumeLoop = { timeline: [volume], loop_function(data) {
    const last = data.values().at(-1);
    if (last.acceptable_volume) { save('volume', last); return false; }
    return true;
  } };
  const locked = {
    type: jsPsychHtmlButtonResponse,
    stimulus: `<div class="screen"><h2>Listening volume set ✓</h2><p>Your listening volume is now set.</p><p><strong>Please do not change the volume on your computer, device, or headphones for the rest of the experiment.</strong></p><p>Keeping the same listening level throughout the experiment is important for the scientific validity of the experiment.</p></div>`,
    choices: ['Continue'], data: { step: 'calibration_volume_confirmed' },
    on_load() { setStudyStage('Calibration 1 / 2'); },
  };
  let side = Math.random() < 0.5 ? 'left' : 'right';
  let retry = false;
  const stereo = {
    type: jsPsychAudioButtonResponse,
    stimulus: () => `/static/stimulis/calibration/${side}.wav`,
    prompt: '<div class="screen"><h2>2. Headphone check</h2><p>Keep your headphones or earphones on and indicate where you hear the sound.</p><p><strong>Where do you hear the sound?</strong></p></div>',
    choices: ['Left', 'Center', 'Right'], response_allowed_while_playing: false,
    data: { step: 'calibration', calibration_test: 'stereo' },
    on_load() { setStudyStage('Calibration 2 / 2'); },
    on_finish(data) {
      data.correct_answer = side;
      data.audioPath = `/static/stimulis/calibration/${side}.wav`;
      data.answer = ['left', 'center', 'right'][data.response];
      data.correct = data.answer === side;
    },
  };
  const retryMessage = {
    timeline: [{ type: jsPsychHtmlButtonResponse,
      stimulus: '<div class="screen"><h2>Make sure you are wearing your headphones right</h2><p>Check that the left and right earpieces are in the correct ears.</p></div>',
      choices: ['Play the sound'], data: { step: 'calibration_stereo_retry' },
      on_load() { setStudyStage('Calibration 2 / 2'); },
    }], conditional_function: () => retry,
  };
  const stereoLoop = { timeline: [retryMessage, stereo], loop_function(data) {
    const last = data.values().at(-1);
    if (last.correct) { save('stereo', last); return false; }
    side = side === 'left' ? 'right' : 'left'; retry = true;
    return true;
  } };
  const trials = [];
  if (!completedKeys.has('calibration|volume')) trials.push(buildStudyPermission('calibration|volume'), volumeLoop, locked);
  if (!completedKeys.has('calibration|stereo')) trials.push(buildStudyPermission('calibration|stereo'), stereoLoop);
  if (trials.length) trials.push({ type: jsPsychHtmlButtonResponse,
    stimulus: '<div class="screen"><h2>Audio Calibration complete</h2></div>',
    choices: ['Start training'], data: { step: 'calibration_complete' },
    on_load() { setStudyStage('Calibration 2 / 2'); },
  });
  return trials;
}

// ==========================================================
// GENERIC QUESTIONNAIRE
// ==========================================================

function buildSliderSurveyTrial(
  jsPsych,
  questions,
  {
    data,
    isTraining = false,
    tagLabel = 'Training',
    onRatingChange = () => {},
    beforeQuestion = () => '',
  } = {}
) {

  const state = {};
  const moved = new Set();


  const tag = '';


  const html =
    '<div class="survey-wrap">' +
    tag +

    questions
      .map(
        (question, index) => `
          ${beforeQuestion(question)}
          <div class="survey-item">

            <p class="survey-question">
              ${question.text}
            </p>

            <div class="slider-row">

              <span class="slider-lbl lbl-left">
                ${question.left}
              </span>

              <div class="rating-track"><input
                type="range"
                id="q${index}"
                class="survey-slider"
                min="0"
                max="100"
                step="1"
                value="50"
                aria-label="${question.text.replace(/<[^>]*>/g, '')}"
                data-question-key="${question.key}"
              ><span class="rating-midpoint" aria-hidden="true"></span><span class="rating-midpoint-label">${question.middle || ''}</span></div>

              <span class="slider-lbl lbl-right">
                ${question.right}
              </span>

            </div>

          </div>
        `
      )
      .join('') +

    '</div>';


  return {

    type:
      jsPsychHtmlButtonResponse,

    stimulus:
      html,

    choices:
      ['Submit'],

    data:
      Object.assign(
        {
          step: 'ratings', questionnaire_version: '2026-11-10',
        },
        data
      ),


    on_load() {
      moved.clear();
      const submit = document.querySelector('#jspsych-html-button-response-btngroup button');
      submit.disabled = true;
      questions.forEach(
        (_, index) => {
          state[index] = 50;
        }
      );


      questions.forEach(
        (_, index) => {

          const slider =
            document.getElementById(
              'q' + index
            );

          if (slider) {

            slider.addEventListener(
              'input',
              () => {

                moved.add(index);
                submit.disabled = moved.size !== questions.length;
                onRatingChange(moved.size === questions.length, moved);
                state[index] =
                  parseInt(
                    slider.value
                  );
              }
            );
          }
        }
      );
    },


    on_finish(trialData) {

      const extra = {};


      questions.forEach(
        (question, index) => {

          extra[question.key] =
            (trialData.ratings_skipped || trialData.skipped_rating_keys?.includes(question.key)) ? null : (state[index] !== undefined
              ? state[index]
              : 50);
        }
      );


      jsPsych.data.addDataToLastTrial(
        extra
      );


      const completeData = {
        ...trialData,
        ...extra,
      };


      const section = trialData.repeatOfTrialKey ? 'consistency' : isTraining ? 'training' : 'test';


      const trialKey =
        experimentalTrialKey(
          section,
          trialData.trialIndex
        );


      // Save immediately after this questionnaire.
      //
      // For main-test trials, update x / total ONLY after
      // Flask confirms the save.
      saveTrialToServer({

        phase:
          window.EXPERIMENT_PHASE,

        trialKey:
          trialKey,

        trialIndex:
          trialData.trialIndex,

        section:
          section,

        soundId:
          trialData.soundId ?? null,

        training:
          isTraining,

        payload:
          completeData,

      }).catch(error => {

        console.error(
          'Questionnaire save failed:',
          error
        );
      });
    },
  };
}


// ==========================================================
// TEMPLATED QUESTIONNAIRE
// ==========================================================
//
// Retained for the other experiment phases.
// We are not changing its behavior yet.
// ==========================================================

function buildTemplatedQuestionTrial(
  jsPsych,
  config,
  {
    data,
    isTraining = false,
    tagLabel = 'Training',
  } = {}
) {

  const {
    directionOptions,
    questions,
  } = config;


  const direction =
    directionOptions[
      Math.floor(
        Math.random() *
        directionOptions.length
      )
    ];


  const fill =
    text =>
      text.replace(
        /\{direction\}/g,
        direction
      );


  const state = {};


  const choiceKeys =
    questions
      .filter(
        question =>
          question.type === 'choice'
      )
      .map(
        question =>
          question.key
      );


  const tag = '';


  const html =
    '<div class="survey-wrap">' +
    tag +

    questions
      .map(
        (question, index) => {

          if (
            question.type === 'choice'
          ) {

            return `
              <div class="survey-item">

                <p class="survey-question">
                  ${fill(question.text)}
                </p>

                <div class="p2-btn-group">

                  ${question.choices
                    .map(
                      choice => `
                        <button
                          type="button"
                          class="p2-choice-btn"
                          data-key="${question.key}"
                          data-choice="${choice}"
                        >
                          ${choice}
                        </button>
                      `
                    )
                    .join('')}

                </div>

              </div>
            `;
          }


          return `
            <div class="survey-item">

              <p class="survey-question">
                ${fill(question.text)}
              </p>

              <div class="slider-row">

                <span class="slider-lbl lbl-left">
                  ${fill(question.left)}
                </span>

                <input
                  type="range"
                  id="q${index}"
                  class="survey-slider"
                  min="0"
                  max="100"
                  value="0"
                >

                <span class="slider-lbl lbl-right">
                  ${fill(question.right)}
                </span>

              </div>

            </div>
          `;
        }
      )
      .join('') +

    '</div>';


  return {

    type:
      jsPsychHtmlButtonResponse,

    stimulus:
      html,

    choices:
      ['Submit'],

    data:
      Object.assign(
        {
          step:
            'ratings',

          Direction_Question:
            direction,
        },
        data
      ),


    on_load() {

      const submitBtn =
        document.querySelector(
          '.jspsych-btn'
        );


      if (!submitBtn) {
        return;
      }


      const updateSubmit =
        () => {

          const allChosen =
            choiceKeys.every(
              key =>
                state[key] !== undefined
            );

          submitBtn.disabled =
            !allChosen;

          submitBtn.classList.toggle(
            'btn-disabled',
            !allChosen
          );
        };


      updateSubmit();


      questions.forEach(
        (question, index) => {

          if (
            question.type === 'slider'
          ) {

            state[question.key] =
              0;

            const slider =
              document.getElementById(
                'q' + index
              );

            if (slider) {

              slider.addEventListener(
                'input',
                event => {

                  state[question.key] =
                    parseInt(
                      event.target.value
                    );
                }
              );
            }
          }
        }
      );


      document
        .querySelectorAll(
          '.p2-choice-btn'
        )
        .forEach(
          button => {

            button.addEventListener(
              'click',
              () => {

                const key =
                  button.dataset.key;


                document
                  .querySelectorAll(
                    `.p2-choice-btn[data-key="${key}"]`
                  )
                  .forEach(
                    otherButton =>
                      otherButton.classList.remove(
                        'selected'
                      )
                  );


                button.classList.add(
                  'selected'
                );


                state[key] =
                  button.dataset.choice;


                updateSubmit();
              }
            );
          }
        );
    },


    on_finish() {

      jsPsych.data.addDataToLastTrial(
        state
      );
    },
  };
}

// ==========================================================
// PHASE 2 — RELATIVE EMOTION QUESTIONNAIRE
// ==========================================================
//
// Both sounds are positioned on the SAME emotional continuum.
//
// 0   = Calm / Quiet / Relaxed
// 100 = Angry / Aggressive / Furious
//
// The two positions are saved independently as:
//   Emotion_A
//   Emotion_B
//
// This function is specific to the Phase-2 pairwise task.
// ==========================================================

function buildRelativeEmotionTrial(
  jsPsych,
  {
    data,
    isTraining = false,
    tagLabel = 'Training',
    emotionQuestion = { text: 'How did sound A feel compared to sound B?', left: 'Calm, relaxed, quiet', right: 'Angry, aggressive, violent' },
    onRatingChange = () => {},
  } = {}
) {

  // Separate rows keep both markers selectable at the neutral midpoint.
  const state = {
    Emotion_A: 50,
    Emotion_B: 50,
  };

  const touched = {
    A: false,
    B: false,
  };


  const tag = '';


  const html = `
    <div class="survey-wrap emotion-survey">
      ${tag}
      <h2 style="font-size:1.5rem;line-height:1.4">${emotionQuestion.text}</h2>
      <p>Please place both sounds on the emotional scale below.</p>
      <p><strong style="color:#3273dc">● Sound A (blue)</strong> &nbsp; <strong style="color:#d95f59">● Sound B (red)</strong></p>
      <div style="display:grid;grid-template-columns:6em minmax(0,1fr) 6em;align-items:center;gap:4px">
        <strong style="text-align:right">${emotionQuestion.left.split(',').map(word => `<span style="display:block">${word.trim()}</span>`).join('')}</strong>
        <div id="emotion-scale-container" style="position:relative;height:145px;margin:0 24px;touch-action:none">
          <div style="position:absolute;top:61px;left:0;right:0;height:8px;background:#b8b8b8;border-radius:3px"></div>
          <div aria-hidden="true" style="position:absolute;left:50%;top:55px;height:19px;border-left:2px solid #555"></div>
          <div id="emotion-marker-a" data-question-key="Emotion_A" role="slider" tabindex="0" aria-label="Sound A emotion" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${state.Emotion_A}"
            style="position:absolute;left:${state.Emotion_A}%;top:12px;transform:translateX(-50%);width:48px;height:48px;border-radius:50%;background:#3273dc;color:white;display:flex;align-items:center;justify-content:center;font-weight:bold;cursor:grab;touch-action:none;user-select:none">A</div>
          <div id="emotion-marker-b" data-question-key="Emotion_B" role="slider" tabindex="0" aria-label="Sound B emotion" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${state.Emotion_B}"
            style="position:absolute;left:${state.Emotion_B}%;top:69px;transform:translateX(-50%);width:48px;height:48px;border-radius:50%;background:#d95f59;color:white;display:flex;align-items:center;justify-content:center;font-weight:bold;cursor:grab;touch-action:none;user-select:none">B</div>
          <span style="position:absolute;top:121px;left:50%;transform:translateX(-50%)">neutral</span>
        </div>
        <strong style="text-align:left">${emotionQuestion.right.split(',').map(word => `<span style="display:block">${word.trim()}</span>`).join('')}</strong>
      </div>
    </div>
  `;

  return {

    type:
      jsPsychHtmlButtonResponse,

    stimulus:
      html,

    choices: [
      'Submit'
    ],

    data:
      Object.assign(
        {
          step: 'ratings',
          rating_format: 'shared_emotion_v1',
          emotion_scale: { min: 0, max: 100, left: emotionQuestion.left, right: emotionQuestion.right },
          questionnaire_version: '2026-11-10',
        },
        data
      ),


    on_load() {
      const scale = document.getElementById('emotion-scale-container');
      const submit = document.querySelector('.jspsych-btn');
      const ready = () => {
        submit.disabled = !(touched.A && touched.B);
        onRatingChange(touched.A && touched.B);
      };
      for (const role of ['A', 'B']) {
        const marker = document.getElementById(`emotion-marker-${role.toLowerCase()}`);
        const update = value => {
          value = Math.max(0, Math.min(100, Math.round(value)));
          const changed = value !== state[`Emotion_${role}`];
          if (changed) touched[role] = true;
          state[`Emotion_${role}`] = value;
          marker.style.left = `${value}%`;
          marker.setAttribute('aria-valuenow', value);
          if (changed) studyScreenTiming.interaction({type: 'input', target: marker});
          ready();
        };
        let dragging = false;
        const move = event => {
          const bounds = scale.getBoundingClientRect();
          if (dragging && bounds.width) update((event.clientX - bounds.left) / bounds.width * 100);
        };
        marker.addEventListener('pointerdown', event => {
          event.preventDefault(); marker.focus(); dragging = true;
          marker.setPointerCapture(event.pointerId); move(event);
        });
        marker.addEventListener('pointermove', move);
        marker.addEventListener('pointerup', event => { move(event); dragging = false; });
        marker.addEventListener('pointercancel', () => { dragging = false; });
        marker.addEventListener('keydown', event => {
          const value = state[`Emotion_${role}`];
          const next = { ArrowLeft:value-1, ArrowDown:value-1, ArrowRight:value+1,
                         ArrowUp:value+1, Home:0, End:100 }[event.key];
          if (next !== undefined) { event.preventDefault(); update(next); }
        });
      }
      ready();
    },


    on_finish(trialData) {

      // ----------------------------------------------------
      // Add the two positions to the local jsPsych data
      // ----------------------------------------------------

      jsPsych.data.addDataToLastTrial({
        Emotion_A:
          trialData.ratings_skipped ? null : state.Emotion_A,

        Emotion_B:
          trialData.ratings_skipped ? null : state.Emotion_B,
      });


      const completeData = {
        ...trialData,

        Emotion_A:
          trialData.ratings_skipped ? null : state.Emotion_A,

        Emotion_B:
          trialData.ratings_skipped ? null : state.Emotion_B,
      };


      const section = window.TURCHET_RETEST ? 'turchet_retest' : (trialData.repeatOfTrialKey ? 'consistency' : isTraining ? 'training' : 'test');


      const trialKey =
        experimentalTrialKey(
          section,
          trialData.trialIndex
        );


      // ----------------------------------------------------
      // Save to database
      // ----------------------------------------------------

      saveTrialToServer({

        phase:
          window.EXPERIMENT_PHASE,

        trialKey:
          trialKey,

        trialIndex:
          trialData.trialIndex,

        section:
          section,

        soundId:
          trialData.soundId ?? null,

        training:
          isTraining,

        payload:
          completeData,

      }).catch(error => {

        console.error(
          'Phase 2 questionnaire save failed:',
          error
        );
      });
    },
  };
}


// ==========================================================
// SHUFFLE
// ==========================================================

function shuffle(arr) {

  const a =
    [...arr];


  for (
    let i = a.length - 1;
    i > 0;
    i--
  ) {

    const j =
      Math.floor(
        Math.random() *
        (i + 1)
      );


    [
      a[i],
      a[j],
    ] = [
      a[j],
      a[i],
    ];
  }


  return a;
}
// Notebook-assigned experiments. USER ID chooses an order; Prolific ID owns saved responses.
async function readStudyJson(response) {
  const text = await response.text();
  try { return JSON.parse(text); }
  catch (_) { throw new Error(`The server returned HTTP ${response.status} instead of JSON. Check the PythonAnywhere error log and verify that all deployment files, including the new practice WAV, were uploaded.`); }
}

async function fetchExperimentJson(url) {
  const response = await fetch(url, { cache: 'no-store' });
  if (!response.ok) {
    let message = `HTTP ${response.status}`;
    try { message = (await response.json()).error || message; } catch (_) {}
    throw new Error(`${url}: ${message}`);
  }
  return response.json();
}

function validateAssignedPlan(plan, phase, userID) {
  const counts = { phase1: 234, phase2: 190, phase3: 180 };
  if (plan?.version !== 3 || plan.phase !== phase || plan.userID !== userID ||
      !Array.isArray(plan.training) || !Array.isArray(plan.test) ||
      plan.test.length !== counts[phase]) {
    throw new Error('Invalid participant plan. Regenerate the version-3 notebook exports.');
  }
  for (const [section, trials] of [['training', plan.training], ['test', plan.test]]) {
    const keys = new Set();
    for (const trial of trials) {
      if (!Number.isInteger(trial.trialIndex) || keys.has(trial.trialIndex)) {
        throw new Error(`Invalid or duplicate ${section} trial index.`);
      }
      keys.add(trial.trialIndex);
      const sounds = phase === 'phase1' ? [trial] : [trial.soundA, trial.soundB];
      if (sounds.some(sound => !sound || !sound.audioPath?.startsWith('/static/') || sound.durationSeconds !== 5)) {
        throw new Error('Assigned trial contains an invalid five-second audio path.');
      }
    }
  }
}

function assignmentSignature(plan) {
  // Flask may reorder object keys; compare canonical representations instead.
  function canonical(value) {
    if (Array.isArray(value)) return value.map(canonical);
    if (value && typeof value === 'object') {
      return Object.fromEntries(Object.keys(value).sort().map(key => [key, canonical(value[key])]));
    }
    return value;
  }
  return JSON.stringify(canonical(plan));
}

function showExperimentLoadingError(error) {
  console.error('Experiment initialization failed:', error);
  const panel = document.createElement('div');
  panel.style.cssText = 'max-width:720px;margin:80px auto;padding:24px';
  const title = document.createElement('h2');
  title.textContent = 'Experiment loading error';
  const detail = document.createElement('pre');
  detail.style.whiteSpace = 'pre-wrap';
  detail.textContent = String(error.message || error);
  panel.append(title, detail);
  document.body.replaceChildren(panel);
}

function prolificStudyMetadata() {
  const params = new URLSearchParams(window.location.search);
  return { STUDY_ID: params.get('STUDY_ID') || null,
    SESSION_ID: params.get('SESSION_ID') || null };
}

function intensitySweeps({ name, source, levels, previewPrefix }) {
  const audio = levels.map(pk =>
    `/static/stimulis/segments_5s/Turchet_baseline/${source}__PK_${pk}dB__first_0-5s.wav`
  );
  const matchedAudio = levels.map((pk, index) => index === levels.length - 1
    ? audio[index]
    : `/static/stimulis/calibration/turchet_preview_${previewPrefix}pk_matched_${pk}.wav`
  );
  return [
    { label: 'Historical original WAV levels', paths: audio },
    { label: 'Historical RMS-spaced WAV levels', paths: matchedAudio },
    { label: 'Rebuilt windowed-PK grid (four selected settings)',
      paths: audio.map(path => path.replace('/Turchet_baseline/', '/Turchet_baseline_pk_rebuilt_v2/')) },
  ].map(sweep => ({ ...sweep, name, levels }));
}

function buildIntensityPreview() {
  const sweeps = [
    ...intensitySweeps({
      name: 'Dress shoes on metal',
      source: 'dress_metal_neutral_0241__H2H_518.76ms',
      levels: ['56.17', '64.58', '72.99', '81.40'],
      previewPrefix: '',
    }),
    ...intensitySweeps({
      name: 'Sneakers on gravel',
      source: 'sneakers_gravel_neutral_0018__H2H_1026.97ms',
      levels: ['61.71', '69.58', '77.45', '85.32'],
      previewPrefix: 'gravel_',
    }),
  ];
  return [
    { type: jsPsychPreload, audio: [...new Set(sweeps.flatMap(sweep => sweep.paths))] },
    {
      type: jsPsychHtmlButtonResponse,
      stimulus: '<div class="screen"><h2>Turchet intensity preview</h2><p>Listen to dress shoes on metal, followed by sneakers on gravel. Each example has two sets in ascending PK order. Both sets for an example end with the same loudest clip. Keep your device volume fixed throughout.</p></div>',
      choices: ['Start listening'],
    },
    ...sweeps.flatMap(({ label, paths, name, levels }, sweep) => paths.map((audioPath, index) => buildListenTrial({
      audioPath,
      choices: [index < paths.length - 1 ? 'Next sound' : sweep < sweeps.length - 1 ? 'Start next set' : 'Finish preview'],
      prompt: `<div class="screen"><h2>${name}</h2><p>${label}</p><p>Sound ${index + 1} / ${paths.length} · PK ${levels[index]} dB</p></div>`,
      data: { step: 'intensity_preview' },
    }))),
  ];
}

function buildEditIntensityPreview(pairs) {
  const audio = [...new Set(pairs.flatMap(pair => [pair.original, pair.edit, pair.matched]))];
  return [
    { type: jsPsychPreload, audio },
    {
      type: jsPsychHtmlButtonResponse,
      stimulus: '<div class="screen"><h2>Edit intensity preview</h2><p>For each example, compare the original with the edit at its stored level, then hear the same pair with the edit matched to the original’s average digital level. Keep your device volume fixed and listen for changes in the footsteps.</p></div>',
      choices: ['Start listening'],
    },
    ...pairs.flatMap((pair, index) => {
      const prompt = (label, sound) => `<div class="screen"><h2>Example ${index + 1} / ${pairs.length} · ${pair.category}</h2><p>${label} · ${sound}</p></div>`;
      const listen = (audioPath, label, sound, next) => buildListenTrial({
        audioPath, choices: [next], prompt: prompt(label, sound), data: { step: 'edit_intensity_preview' },
      });
      return [
        listen(pair.original, 'Stored WAV levels', 'Original', 'Play edit'),
        listen(pair.edit, 'Stored WAV levels', 'Edit', 'Compare at matched levels'),
        listen(pair.original, 'RMS-matched comparison', 'Original', 'Play matched edit'),
        listen(pair.matched, 'RMS-matched comparison', 'Edit', 'Show measured difference'),
        {
          type: jsPsychHtmlButtonResponse,
          stimulus: `<div class="screen"><h2>Example ${index + 1} · ${pair.category}</h2><p>Edit alpha = ${pair.alpha}</p><p><strong>Before matching</strong>, the edit was ${pair.rms.toFixed(1)} dB higher in whole-clip RMS and ${pair.peak.toFixed(1)} dB higher in median matched footstep peak level.</p><p><strong>For the RMS-matched comparison</strong>, the edit was turned down by ${pair.rms.toFixed(1)} dB to match the original’s whole-clip RMS.</p></div>`,
          choices: [index === pairs.length - 1 ? 'Finish preview' : 'Next example'],
        },
      ];
    }),
  ];
}

async function runTurchetRetest(jsPsych, buildTrial) {
  archiveLegacyStudyJobs();
  await flushStudyOutbox();
  const response = await fetch('/api/turchet-retest', { method: 'POST' });
  const retest = await readStudyJson(response);
  if (!response.ok) throw new Error(retest.error || 'Could not open the Turchet retest.');
  window.TURCHET_RETEST = true;
  window.PROLIFIC_ID = retest.prolificID;
  window.ASSIGNED_USER_ID = retest.userID;
  window.STUDY_SESSION_TOKEN = retest.session_token;

  const audio = retest.remaining.flatMap(trial => [trial.soundA.audioPath, trial.soundB.audioPath]);
  const timeline = [];
  if (audio.length) timeline.push({ type: jsPsychPreload, audio: [...new Set(audio)] });
  timeline.push({
    type: jsPsychHtmlButtonResponse,
    stimulus: `<div class="screen"><h2>Phase 2 Turchet retest</h2><p>${retest.total - retest.remaining.length} / ${retest.total} pairs completed. Keep your current listening volume fixed.</p></div>`,
    choices: [audio.length ? 'Start listening' : 'Finish'],
  });
  confirmedMainTrialKeys = new Set(retest.completed);
  assignedMainTrialKeys = new Set([
    ...confirmedMainTrialKeys,
    ...retest.remaining.map(trial => experimentalTrialKey('turchet_retest', trial.trialIndex)),
  ]);
  setExperimentProgress(confirmedMainTrialKeys.size, retest.total);
  for (const trial of retest.remaining) {
    timeline.push({
      timeline: [
        buildStudyPermission(experimentalTrialKey('turchet_retest', trial.trialIndex)),
        ...buildTrial(trial, retest.questions, false),
      ],
    });
  }
  await jsPsych.run(instrumentStudyTimeline(timeline));
}

async function runAssignedExperiment(jsPsych, phase, buildTrial) {
  try {
    const params = new URLSearchParams(window.location.search);
    const prolificID = [...params]
      .find(([key, value]) => ['prolificid', 'prolific_pid'].includes(key.toLowerCase()) && value.trim())?.[1].trim();
    if (!prolificID) {
      throw new Error(`The URL is missing a Prolific ID. Open the full study link (for example, /${phase}?prolificID=YOUR_ID).`);
    }
    window.PROLIFIC_ID = prolificID;
    if (phase === 'phase2' && window.PROLIFIC_ID === 'turchet-retest') {
      await runTurchetRetest(jsPsych, buildTrial);
      return;
    }
    if (phase === 'phase2' && window.PROLIFIC_ID === 'edit-intensity') {
      window.STUDY_COMPLETION_PREVIEW = true;
      const pairs = await fetchExperimentJson('/static/stimulis/calibration/edit_intensity_preview.json?v=3');
      await jsPsych.run(buildEditIntensityPreview(pairs));
      return;
    }
    if (phase === 'phase2' && window.PROLIFIC_ID === 'intensity') {
      window.STUDY_COMPLETION_PREVIEW = true;
      await jsPsych.run(buildIntensityPreview());
      return;
    }
    const attentionPreview = /^attention([1-5])$/.exec(window.PROLIFIC_ID);
    if (window.PROLIFIC_ID === 'last screen' || window.PROLIFIC_ID === 'break' || attentionPreview) {
      window.STUDY_COMPLETION_PREVIEW = true;
      let preview;
      if (window.PROLIFIC_ID === 'last screen') preview = buildFinalFeedback(phase);
      else if (window.PROLIFIC_ID === 'break') preview = buildBreakScreen();
      else {
        const response = await fetch('/api/attention/preview', { method: 'POST' });
        const audio = await readStudyJson(response);
        if (!response.ok) throw new Error(audio.error || 'Could not prepare the audio preview.');
        preview = buildAttentionCheck({ id: Number(attentionPreview[1]) - 1 }, phase, audio).timeline[1];
      }
      await jsPsych.run([preview]);
      return;
    }
    const registration = await fetch('/api/participant', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prolificID: window.PROLIFIC_ID, phase }),
    });
    const participant = await readStudyJson(registration);
    if (!registration.ok) throw new Error(participant.error || 'Participant registration failed');
    const userID = participant.userID;
    window.STUDY_SESSION_TOKEN = participant.session_token;
    archiveLegacyStudyJobs();
    window.ASSIGNED_USER_ID = userID;
    const locationURL = new URL(window.location.href);
    locationURL.searchParams.set('userID', userID);
    window.history.replaceState(null, '', locationURL);
    // Record URL identifiers immediately, even if no question is completed.
    await durableStudyPost('/api/event', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ event_id: crypto.randomUUID(),
        prolificID: window.PROLIFIC_ID, userID, phase,
        client_time: new Date().toISOString(),
        payload: { step: 'participant_context', ...prolificStudyMetadata() } }),
    });
    await flushStudyOutbox();
    window.EXPERIMENT_PHASE = phase;

    const [assigned, phaseQuestions, trainingManifest, phaseOneQuestions] = await Promise.all([
      participant.trial_order,
      fetchExperimentJson(`/static/js/questions_${phase}.json`),
      fetchExperimentJson('/static/stimulis/training/manifest.json'),
      phase === 'phase3' ? fetchExperimentJson('/static/js/questions_phase1.json') : null,
    ]);
    validateAssignedPlan(assigned, phase, userID);
    if (!Array.isArray(phaseQuestions) || !phaseQuestions.length) throw new Error('Questionnaire is empty or invalid.');
    if (phase === 'phase3' && (
      phaseOneQuestions?.[0]?.key !== 'audibilite_son' ||
      phaseQuestions.map(question => question.key).join(',') !== 'ground_type,walker_identity,environment'
    )) {
      throw new Error('Phase 3 questionnaire files are out of date. Deploy the updated question files and reload.');
    }
    const questions = phase === 'phase3' ? [phaseOneQuestions[0], ...phaseQuestions] : phaseQuestions;

    const state = await loadPhaseSession(phase);
    let session = state.session;
    if (!session) session = (await createPhaseSession(phase, assigned)).session;
    if (!session?.trial_order || assignmentSignature(session.trial_order) !== assignmentSignature(assigned)) {
      throw new Error('This Prolific ID already has a different saved assignment. Use its original userID, or a fresh test prolificID.');
    }
    const fixedTraining = participant.training || trainingManifest[phase];
    const trainingCount = phase === 'phase2' ? 3 : 4;
    const savedPhaseThreePractice = phase === 'phase3' && participant.training?.length === 3;
    if (!Array.isArray(fixedTraining) || (fixedTraining.length !== trainingCount && !savedPhaseThreePractice)) {
      throw new Error(`Training manifest must contain ${trainingCount} examples for ${phase}.`);
    }
    const plan = { ...session.trial_order, training: fixedTraining };
    validateAssignedPlan(plan, phase, userID);
    const completed = completedTrialKeySet(state.completed);
    const isDone = (trial, section) => completed.has(experimentalTrialKey(section, trial.trialIndex));
    const remaining = plan.test.filter(trial => !isDone(trial, 'test'));
    const training = plan.training.filter(trial => !isDone(trial, 'training'));
    assignedMainTrialKeys = new Set(plan.test.map(trial => experimentalTrialKey('test', trial.trialIndex)));
    confirmedMainTrialKeys = new Set([...assignedMainTrialKeys].filter(key => completed.has(key)));
    setExperimentProgress(confirmedMainTrialKeys.size, assignedMainTrialKeys.size);

    const audioPaths = [...training, ...remaining].flatMap(trial => phase === 'phase1'
      ? [trial.audioPath] : [trial.soundA.audioPath, trial.soundB.audioPath]);
    const calibrationAudio = participant.calibration_audio;
    if (!completed.has('calibration|volume')) audioPaths.push(...calibrationAudio);
    if (!completed.has('calibration|stereo')) audioPaths.push('/static/stimulis/calibration/left.wav', '/static/stimulis/calibration/right.wav');
    const timeline = [{
      type: jsPsychPreload, audio: [...new Set(audioPaths)], show_progress_bar: true,
      message: '<p>Loading assigned audio files, please wait…</p>',
      error_message: '<p>Audio loading failed. Check the Flask terminal and refresh.</p>',
    }];
    const paired = phase !== 'phase1';
    const qualityReminder = '<p>Please wear your headphones correctly, listen carefully, and answer honestly. We include attention checks and review response quality. Random or inattentive responding may result in rejection of your submission and non-payment after review.</p>';
    if (completed.size) {
      timeline.push({ type: jsPsychHtmlButtonResponse,
        stimulus: `<div class="screen"><h2>Welcome back</h2><p>${plan.test.length - remaining.length} / ${plan.test.length} trials completed.</p><p>Please return to a quiet environment and put your headphones on before resuming.</p><p></p></div>`,
        choices: ['Resume'] });
    } else {
      timeline.push({ type: jsPsychHtmlButtonResponse,
        stimulus: `<div class="screen"><h2>Welcome to this scientific listening study,</h2>
        <p>Please read these instructions carefully before starting.</p>
        <ul class="instruction-list"><li>Wear <strong>headphones or earphones in both ears</strong> (charged if wireless) and disable noise cancellation or any other type of audio enhancement.</li>
        <li>Make sure you are on a computer or laptop (not a smartphone) and in a quiet place.</li>
        <li>Make sure you won't be disturbed for the duration of the experiment (tell the people around you that you should not be disturbed, close all other applications on your device, put you phone away and in "do not disturb" mode, etc.)</li>
        <li>Put this browser window in <strong>full screen</strong>.</li></ul>
        <p>The study has three stages: <strong>calibration → practice → main study</strong>. It should last about <strong>${phase === 'phase2' ? '1h15' : '1h30'}</strong>, with a 2-minute break every 12 minutes of trials.</p>
        <p>For this study to yield valid scientific conclusions, we rely on you to carefully follow the instructions, listen attentively to the sounds and answer the questions honestly and thoughtfully. Various technical and attention checks have been included and we reserve the right to reject your submission should you fail too many of these checks.</p><p><strong>Use of AI is prohibited.</strong> We systematically check for AI-assisted/botted submissions and will reject them.</p><p>Thank you for your time and contribution to this study!</p></div>`,
        choices: ['Continue'] });
    }
    timeline.push(...buildCalibrationTrials(completed, calibrationAudio));
    if (training.length) timeline.push({ type: jsPsychHtmlButtonResponse,
      stimulus: phase === 'phase1' ? `<div class="screen"><h2>Practice</h2>
      <p>You will now complete <strong>${plan.training.length} trials</strong> to familiarize yourself with the task. At the beginning of each trial, you will listen to a <strong>5-second sound</strong>.</p>
      <p>Then we will ask you:</p><ol class="instruction-list" type="i"><li>Whether you heard anything at all and, if you did, whether that included footsteps (or footsteps-like sounds).</li><li>Did it sound like something went wrong with the recording, with some audio artefacts overlaid on the sound, as you could get, for example through saturation, a faulty microphone, electrical noise, a corrupted audio file, etc. (For this question, background voices, music or ambient sounds <strong>do not count</strong> as audio artifacts)</li><li><strong>Irrespective of the presence of footsteps</strong> and ignoring any audio artifact, did the sound feel natural to you? Like something that you could actually hear in the real world? Or did it feel synthetic/made-up?</li></ol>
      <p>In practice, as in the main experiment, each sound will be played <strong>only once and cannot be replayed</strong>. Please listen carefully.</p>
      <p>If for any reason you get disconnected, use the link in Prolific to reconnect to the experiment. You will automatically continue where you left off.</p></div>` : `<div class="screen"><h2>Practice</h2>
      <p>You will now complete <strong>${plan.training.length} practice trials</strong> to familiarize yourself with the task. At the beginning of each trial, you will hear <strong>two 5-second sounds</strong>: Sound A, then Sound B.</p>
      <p>Then we will ask you:</p><ol class="instruction-list">
      ${phase === 'phase2' ? `<li>Whether you heard anything in Sound A and in Sound B, separately.</li>
      <li>How did the sounds feel on a scale from <strong>calm/relaxed/quiet</strong> on one end to <strong>angry/aggressive/violent</strong> on the other end? You will place both sounds on that scale.</li>` : `
      <li>Whether Sound A contains sounds that may be footsteps. And same question for sound B.</li>
      <li>Whether it sounded like the person was walking over the same type of ground in both sounds? (for example, concrete vs gravel vs leaves, etc.).</li>
      <li>Whether it sounded like the same person was walking in both sounds (it's fine if they sound angrier or calmer, as long as it could plausibly be the same person walking).</li>
      <li>Whether there were any background sounds (for example, voices, music and other ambient sounds).</li>
      <li>Whether the background sounds were the same in both sounds.</li>`}
      </ol><p>There is no preferred answer: give your own impression.</p>
      ${phase === 'phase2' ? '<p>A lot, but not all, of the sounds will be footstep sounds. Please tell us how the sounds feel to you, whether or not they contain footsteps.</p>' : ''}
      <p>In practice, as in the main experiment, each sound will be played <strong>only once and cannot be replayed</strong>. Please listen carefully. Keep your headphones on and your calibrated volume unchanged.</p>
      <p>If you get disconnected, use the link in Prolific to reconnect. You will automatically continue where you left off.</p></div>`,
      choices: ['Start practice'], on_load() { setStudyStage('Practice'); } });
    timeline.push(...training.map(trial => ({
      timeline: [buildStudyPermission(experimentalTrialKey('training', trial.trialIndex)), ...buildTrial(trial, questions, true)],
      on_timeline_start() { setStudyStage(`Practice ${plan.training.indexOf(trial) + 1} / ${plan.training.length}`); },
    })));
    if (training.length) timeline.push({ type: jsPsychHtmlButtonResponse,
      stimulus: `<div class="screen"><h3>Practice complete</h3><p>You are now ready for the main study. There are ${plan.test.length} trials, with a 2-minute break every 12 minutes of trials.</p></div>`, choices: ['Start the study'], on_load() { setStudyStage(null); } });

    const breakClockKey = `study-trial-time:${window.PROLIFIC_ID}:${phase}`;
    let trialTimeSinceBreak = Number(localStorage.getItem(breakClockKey)) || 0;
    const breakIntervalMs = 12 * 60 * 1000;
    const catches = attentionCheckSchedule(phase, userID, plan.test.length);
    const emittedCatches = new Set();
    for (const trial of remaining) {
      timeline.push({
        timeline: [{
          ...buildBreakScreen(),
          on_finish() {
            trialTimeSinceBreak = 0;
            localStorage.removeItem(breakClockKey);
          },
        }],
        conditional_function: () => trialTimeSinceBreak >= breakIntervalMs,
      });
      // Insert due, unfinished checks, including one interrupted just before a refresh.
      for (const check of catches.filter(check => check.after <= trial.trialIndex)) {
        if (!emittedCatches.has(check.id) && !completed.has(`attention|${check.id}`)) {
          timeline.push(buildAttentionCheck(check, phase));
          emittedCatches.add(check.id);
        }
      }
      let trialStartedAt;
      timeline.push({
        timeline: [
          buildStudyPermission(experimentalTrialKey('test', trial.trialIndex)),
          {
            timeline: buildTrial(trial, questions, false),
            on_timeline_start() {
              setStudyStage(null);
              trialStartedAt = performance.now();
            },
            on_timeline_finish() {
              trialTimeSinceBreak += performance.now() - trialStartedAt;
              localStorage.setItem(breakClockKey, String(trialTimeSinceBreak));
            },
          },
        ],
      });
    }
    for (const check of catches) {
      if (!emittedCatches.has(check.id) && !completed.has(`attention|${check.id}`)) {
        timeline.push(buildAttentionCheck(check, phase));
      }
    }
    if (!completed.has('feedback|final')) {
      const repeatKey = experimentalTrialKey('consistency');
      if (!completed.has(repeatKey)) timeline.push(...buildConsistencyTrial(buildTrial, questions, plan.test[0]));
      timeline.push({ timeline: [buildStudyPermission('feedback|final'), buildFinalFeedback(phase)] });
    }
    console.info(`[${phase}] USER ID ${userID}: ${plan.test.length} assigned, ${remaining.length} remaining.`);
    await jsPsych.run(instrumentStudyTimeline(timeline));
  } catch (error) {
    showExperimentLoadingError(error);
  }
}

// Audibility is recorded even when the subsequent ratings are skipped.
function buildSurveyTrial(jsPsych, questions, options = {}) {
  if (window.EXPERIMENT_PHASE === 'phase1') return buildPhaseOneSurvey(jsPsych, questions, options);
  if (window.EXPERIMENT_PHASE === 'phase3') return buildPhaseThreeSurvey(jsPsych, questions, options);
  return buildPairedSurvey(jsPsych, questions, options);
}

function buildPhaseThreeSurvey(jsPsych, [footstepQuestion, ...questions], options) {
  const roles = ['A', 'B'];
  const footstepLabels = [
    'I didn’t hear anything at all or I heard something, but there were clearly no footsteps',
    footstepQuestion.answer3,
  ];
  const footsteps = { A: 2, B: 2 };
  const backgrounds = { A: true, B: true };
  let moved = new Set();
  let update;
  const bothHaveFootsteps = () => roles.every(role => footsteps[role] === 2);
  const bothHaveBackground = () => roles.every(role => backgrounds[role] === true);
  const backgroundQuestions = `<div class="paired-audibility">${roles.map(role =>
    `<fieldset class="audibility-options"><legend>Sound ${role}: Was there a background (for example, voices, music and other ambient sounds)?</legend>
      <label><input type="radio" name="background-${role}" value="yes" checked> Yes</label>
      <label><input type="radio" name="background-${role}" value="no"> No</label>
    </fieldset>`).join('')}</div>`;
  const trial = buildSliderSurveyTrial(jsPsych, questions, {
    ...options,
    beforeQuestion: question => question.key === 'environment' ? backgroundQuestions : '',
    onRatingChange(_, movedSliders) { moved = movedSliders; update(); },
  });
  const load = trial.on_load;
  const finish = trial.on_finish;
  trial.stimulus = `<div class="survey-wrap paired-survey">
    <div class="paired-audibility">${roles.map(role =>
      `<fieldset class="audibility-options"><legend>Sound ${role}: ${footstepQuestion.text}</legend>
        ${footstepLabels.map((label, index) =>
          `<label><input type="radio" name="footsteps-${role}" value="${index + 1}"${index === 1 ? ' checked' : ''}> ${label}</label>`).join('')}
      </fieldset>`).join('')}</div>
    <div id="paired-ratings" hidden>${trial.stimulus}</div>
  </div>`;
  trial.on_load = () => {
    footsteps.A = footsteps.B = 2;
    backgrounds.A = backgrounds.B = true;
    moved = new Set();
    load();
    const submit = document.querySelector('#jspsych-html-button-response-btngroup button');
    const ratings = document.getElementById('paired-ratings');
    const environment = ratings.querySelector('[data-question-key="environment"]').closest('.survey-item');
    update = () => {
      ratings.hidden = !bothHaveFootsteps();
      environment.hidden = !bothHaveBackground();
      submit.disabled = bothHaveFootsteps() &&
        questions.some((question, index) => (question.key !== 'environment' || bothHaveBackground()) && !moved.has(index));
    };
    for (const role of roles) {
      document.querySelectorAll(`input[name="footsteps-${role}"]`).forEach(input => input.addEventListener('change', () => {
        footsteps[role] = Number(input.value);
        update();
      }));
      document.querySelectorAll(`input[name="background-${role}"]`).forEach(input => input.addEventListener('change', () => {
        backgrounds[role] = input.value === 'yes';
        update();
      }));
    }
    update();
  };
  trial.on_finish = data => {
    const skip = !bothHaveFootsteps();
    Object.assign(data, {
      audibilite_son_A: footsteps.A, audibilite_son_B: footsteps.B,
      heard_sound_A: footsteps.A === 2 ? true : null, heard_sound_B: footsteps.B === 2 ? true : null,
      footstep_response_format: 'binary',
      heard_background_A: skip ? null : backgrounds.A,
      heard_background_B: skip ? null : backgrounds.B,
      ratings_skipped: skip, skip_reason: skip ? 'no_plausible_footsteps' : null,
      skipped_rating_keys: skip ? questions.map(q => q.key) : bothHaveBackground() ? [] : ['environment'],
      questionnaire_version: '2026-11-11',
      audibility_labels: footstepLabels,
      question_order: ['audibilite_son_A', 'audibilite_son_B', 'ground_type', 'walker_identity',
        'heard_background_A', 'heard_background_B', 'environment'],
    });
    finish(data);
  };
  return trial;
}

function buildPairedSurvey(jsPsych, questions, options = {}) {
  const isPhase2 = window.EXPERIMENT_PHASE === 'phase2';
  const heard = { A: true, B: true };
  let ratingsReady = false;
  let update = null;
  const settings = { ...options, emotionQuestion: questions[0],
    onRatingChange(ready) { ratingsReady = ready; if (update) update(); } };
  const trial = isPhase2
    ? buildRelativeEmotionTrial(jsPsych, settings) : buildSliderSurveyTrial(jsPsych, questions, settings);
  const load = trial.on_load, finish = trial.on_finish;
  trial.stimulus = `<div class="survey-wrap paired-survey"><div class="paired-audibility">${['A', 'B'].map(role => `<fieldset class="audibility-options"><legend>Sound ${role}: ${isPhase2 ? 'Did you hear anything?' : 'did you hear something?'}</legend><label><input type="radio" name="heard-${role}" value="no"> No, I didn’t hear anything</label><label><input type="radio" name="heard-${role}" value="yes" checked> Yes, I heard something</label></fieldset>`).join('')}</div><div id="paired-ratings">${trial.stimulus}</div></div>`;
  trial.on_load = () => {
    heard.A = heard.B = true; ratingsReady = false; update = null;
    load();
    const submit = document.querySelector('#jspsych-html-button-response-btngroup button');
    update = () => {
      const skip = heard.A === false || heard.B === false;
      document.getElementById('paired-ratings').hidden = skip;
      submit.disabled = !skip && !ratingsReady;
    };
    for (const role of ['A', 'B']) document.querySelectorAll(`input[name="heard-${role}"]`).forEach(input => input.addEventListener('change', () => { heard[role] = input.value === 'yes'; update(); }));
    update();
  };
  trial.on_finish = data => {
    const skip = heard.A === false || heard.B === false;
    Object.assign(data, { heard_sound_A: heard.A, heard_sound_B: heard.B,
      ratings_skipped: skip, skip_reason: skip ? 'inaudible' : null,
      questionnaire_version: '2026-11-10', question_order: questions.map(q => q.key) });
    finish(data);
  };
  return trial;
}


// Five independently stratified instruction checks; stable across refreshes.
function attentionCheckSchedule(phase, userID, count) {
  let seed = 2166136261;
  for (const char of `${phase}:${userID}:attention-v1`) seed = Math.imul(seed ^ char.charCodeAt(0), 16777619) >>> 0;
  const random = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
  return Array.from({ length: 5 }, (_, id) => {
    const low = Math.max(1, Math.floor(id * count / 5));
    const high = Math.floor((id + 1) * count / 5) - 1;
    const after = low + Math.floor(random() * (high - low + 1));
    random(); // Preserve the existing check placement sequence.
    return { id, after };
  });
}

function buildAttentionCheck(check, phase, previewAudio = null) {
  const key = `attention|${check.id}`;
  const context = () => previewAudio || studyAttentionContexts[key];
  let audio = null;
  let audioUrl = null;
  let loaded = false;
  let playbackAttempts = 0;
  let playbackErrors = 0;
  const trial = {
    type: jsPsychHtmlButtonResponse,
    stimulus: '<div class="screen"><p>Please listen carefully</p><button type="button" class="jspsych-btn" id="attention-play">▶ Play sound</button><p id="attention-status" role="status"></p><h3 id="attention-question" hidden>Select the number you heard</h3></div>',
    choices: () => context().choices.map(String),
    data: { step: 'attention', phase, userID: window.ASSIGNED_USER_ID, attention_id: check.id,
            attention_kind: 'spoken_digit_v1' },
    on_load() {
      loaded = false;
      playbackAttempts = 0;
      playbackErrors = 0;
      const play = document.getElementById('attention-play');
      const group = document.getElementById('jspsych-html-button-response-btngroup');
      const status = document.getElementById('attention-status');
      const question = document.getElementById('attention-question');
      const enableAnswers = enabled => {
        group.hidden = !enabled;
        question.hidden = !enabled;
        group.querySelectorAll('button').forEach(button => button.disabled = !enabled);
      };
      enableAnswers(false);

      const prepare = async () => {
        play.disabled = true;
        status.textContent = 'Loading sound…';
        const controller = new AbortController();
        const timeout = setTimeout(() => controller.abort(), 15000);
        try {
          const response = await fetch(context().audio_url, { cache: 'no-store', signal: controller.signal });
          if (!response.ok) throw new Error('Could not download audio');
          const blob = await response.blob();
          if (!blob.size || !blob.type.startsWith('audio/')) throw new Error('Invalid audio response');
          audioUrl = URL.createObjectURL(blob);
          status.textContent = '';
          play.textContent = '▶ Play sound';
        } catch {
          playbackErrors++;
          status.textContent = 'The sound could not load. Please try again.';
          play.textContent = 'Retry loading sound';
        } finally {
          clearTimeout(timeout);
          play.disabled = false;
        }
      };

      play.onclick = () => {
        if (!audioUrl) { void prepare(); return; }
        playbackAttempts++;
        play.disabled = true;
        enableAnswers(false);
        status.textContent = 'Playing…';
        const attempt = audio = new Audio();
        attempt.volume = 1;
        let timeout;
        const finishAttempt = () => {
          if (audio !== attempt) return false;
          clearTimeout(timeout);
          audio = null;
          play.disabled = false;
          return true;
        };
        const failure = () => {
          if (!finishAttempt()) return;
          playbackErrors++;
          attempt.pause();
          enableAnswers(loaded);
          status.textContent = 'The sound could not play in full. Please try again.';
        };
        attempt.addEventListener('error', failure, { once: true });
        attempt.addEventListener('ended', () => {
          if (!Number.isFinite(attempt.duration) || attempt.currentTime < attempt.duration - .05) {
            failure();
            return;
          }
          if (!finishAttempt()) return;
          loaded = true;
          play.textContent = '▶ Replay sound';
          status.textContent = '';
          enableAnswers(true);
        }, { once: true });
        timeout = setTimeout(failure, 15000);
        attempt.src = audioUrl;
        attempt.play().catch(failure);
      };
      void prepare();
    },
    async on_finish(data) {
      if (audio) { audio.pause(); audio = null; }
      if (audioUrl) { URL.revokeObjectURL(audioUrl); audioUrl = null; }
      if (window.STUDY_COMPLETION_PREVIEW) return;
      Object.assign(data, { selected_number: context().choices[data.response],
        audioPath: context().audio_url, choices: context().choices, playback_completed: loaded,
        playback_attempts: playbackAttempts, playback_errors: playbackErrors });
      try {
        await saveTrialToServer({ phase, trialKey: key, section: 'attention', payload: data });
      } catch (error) { showExperimentLoadingError(error); }
    },
  };
  return { timeline: [buildStudyPermission(key), trial] };
}


// Durable same-browser outbox. Each request is persisted before transmission.
const STUDY_OUTBOX_KEY = 'listening-study-outbox-v1';
function readStudyOutbox() { return JSON.parse(localStorage.getItem(STUDY_OUTBOX_KEY) || '[]'); }
function putStudyOutbox(jobs) { localStorage.setItem(STUDY_OUTBOX_KEY, JSON.stringify(jobs)); }
function showSavingStatus() {
  let status = document.getElementById('study-save-status');
  if (!status) {
    status = document.createElement('div'); status.id = 'study-save-status';
    status.style.cssText = 'position:fixed;bottom:0;left:0;right:0;background:#fff0c2;padding:12px;z-index:20000;text-align:center';
    status.setAttribute('role', 'status'); document.body.appendChild(status);
  }
  status.textContent = 'Some responses are waiting to save. Keep this page open and reconnect to the server.';
}
async function transmitStudyJob(job) {
  const response = await fetch(job.url, job.options);
  if (!response.ok) {
    const detail = await response.json().catch(() => ({}));
    if (response.status === 425 && Number.isFinite(detail.retry_after_seconds)) {
      await new Promise(resolve => setTimeout(resolve, Math.min(30000, Math.max(100, detail.retry_after_seconds * 1000 + 150))));
      return transmitStudyJob(job);
    }
    if (response.status >= 400 && response.status < 500 && response.status !== 429) {
      archiveStudyJobs([job], 'server_rejected');
      putStudyOutbox(readStudyOutbox().filter(item => item.id !== job.id));
    }
    throw new Error(detail.error || `Saving failed: HTTP ${response.status}`);
  }
  confirmMainTrial(job);
  putStudyOutbox(readStudyOutbox().filter(item => item.id !== job.id));
  if (!readStudyOutbox().length) document.getElementById('study-save-status')?.remove();
  return response;
}
async function durableStudyPost(url, options) {
  const body = JSON.parse(options.body);
  body.session_token = body.session_token || window.STUDY_SESSION_TOKEN;
  options = { ...options, body: JSON.stringify(body) };
  const job = { id: crypto.randomUUID(), url, options };
  putStudyOutbox([...readStudyOutbox(), job]);
  return transmitStudyJob(job);
}
async function flushStudyOutbox() {
  for (const job of readStudyOutbox()) await transmitStudyJob(job);
}
async function waitForStudySaves() {
  for (;;) {
    try { await flushStudyOutbox(); return; }
    catch (_) {
      showSavingStatus();
      await new Promise(resolve => {
        const button = document.createElement('button');
        button.className = 'jspsych-btn'; button.textContent = 'Retry saving responses';
        button.onclick = () => { button.remove(); resolve(); };
        document.getElementById('study-save-status').appendChild(button);
      });
    }
  }
}
window.addEventListener('online', () => flushStudyOutbox().catch(showSavingStatus));

function buildPhaseOneSurvey(jsPsych, questions, options) {
  const trial = buildSliderSurveyTrial(jsPsych, questions.slice(1), options);
  const originalLoad = trial.on_load;
  const originalFinish = trial.on_finish;
  let answer = 2;
  const moved = new Set();
  trial.stimulus = `<div class="survey-wrap phase-one-survey"><fieldset class="audibility-options"><legend>Did you hear footsteps?</legend>${[questions[0].left, questions[0].answer2, questions[0].answer3].map((label, index) => `<label><input type="radio" name="heard" value="${index}"${index === 2 ? ' checked' : ''}> ${label}</label>`).join('')}</fieldset><div id="phase-one-ratings">${trial.stimulus}</div></div>`;
  trial.on_load = () => {
    originalLoad(); answer = 2; moved.clear();
    const submit = document.querySelector('#jspsych-html-button-response-btngroup button');
    const update = () => {
      document.getElementById('phase-one-ratings').hidden = answer === 0;
      submit.disabled = answer !== 0 && moved.size !== questions.length - 1;
    };
    document.querySelectorAll('input[name="heard"]').forEach(input => input.addEventListener('change', () => { answer = Number(input.value); update(); }));
    questions.slice(1).forEach((q, index) => document.getElementById(`q${index}`).addEventListener('input', () => { moved.add(index); update(); }));
    update();
  };
  trial.on_finish = data => {
    Object.assign(data, { audibilite_son: answer, heard_sound: answer !== 0,
      ratings_skipped: answer === 0, skip_reason: answer === 0 ? 'inaudible' : null,
      audibility_labels: [questions[0].left, questions[0].answer2, questions[0].answer3],
      question_order: questions.map(q => q.key) });
    originalFinish(data);
  };
  return trial;
}

function buildFinalFeedback(phase) {
  return {
    type: jsPsychHtmlButtonResponse, choices: [],
    stimulus: `<div class="screen"><h2>Before you finish</h2><form id="final-feedback">
      <fieldset class="audibility-options"><legend>Did you end up changing the volume at any point during the experiment?</legend>
      <label><input type="radio" name="volume_changed" value="yes" required> Yes</label>
      <label><input type="radio" name="volume_changed" value="no" required> No</label></fieldset>
      <div id="volume-reason-field" hidden><label for="volume-reason">Please explain briefly what happened.</label><textarea id="volume-reason" maxlength="4000" rows="3"></textarea></div>
      <label for="general-feedback">General feedback (optional)</label><p>Anything you think might be helpful for us to know?</p>
      <textarea id="general-feedback" maxlength="10000" rows="4"></textarea>
      <button type="submit" class="jspsych-btn">Submit</button></form></div>`,
    data: { step: 'feedback', phase, questionnaire_version: '2026-11-10' },
    on_load() {
      setStudyStage('Feedback');
      const form = document.getElementById('final-feedback');
      const reason = document.getElementById('volume-reason');
      form.addEventListener('change', () => {
        const yes = form.elements.volume_changed.value === 'yes';
        document.getElementById('volume-reason-field').hidden = !yes; reason.required = yes;
        reason.setCustomValidity('');
      });
      reason.addEventListener('input', () => reason.setCustomValidity(''));
      form.addEventListener('submit', event => {
        event.preventDefault();
        const changed = form.elements.volume_changed.value === 'yes';
        if (changed && !reason.value.trim()) { reason.setCustomValidity('Please explain briefly what happened.'); reason.reportValidity(); return; }
        jsPsych.finishTrial({ volume_changed: changed, volume_change_reason: changed ? reason.value.trim() : null,
          general_feedback: document.getElementById('general-feedback').value.trim() });
      });
    },
    on_finish(data) {
      if (window.STUDY_COMPLETION_PREVIEW) return;
      saveTrialToServer({ phase, trialKey: 'feedback|final', section: 'feedback', training: false, payload: data })
        .catch(error => console.error('Feedback save failed:', error));
    },
  };
}


// Local archives preserve old/offline or rejected responses for recovery, but cannot
// silently promote unverified answers to completed experimental trials.
function archiveStudyJobs(jobs, reason) {
  const key = 'listening-study-unverified-outbox-v1';
  const previous = JSON.parse(localStorage.getItem(key) || '[]');
  const known = new Set(previous.map(job => job.id));
  localStorage.setItem(key, JSON.stringify([...previous, ...jobs.filter(job => !known.has(job.id)).map(job => ({...job, archive_reason: reason}))]));
}
function archiveLegacyStudyJobs() {
  const old = readStudyOutbox().filter(job => {
    const data = JSON.parse(job.options.body);
    return !data.session_token || (job.url === '/api/save-trial' && !data.trial_ticket);
  });
  if (old.length) {
    archiveStudyJobs(old, 'predates_server_permissions');
    const ids = new Set(old.map(job => job.id));
    putStudyOutbox(readStudyOutbox().filter(job => !ids.has(job.id)));
    console.warn('Older unsent responses retained in listening-study-unverified-outbox-v1. Unfinished trials will be replayed.');
  }
}
const studyTrialTickets = {};
const studyAttentionContexts = {};
function buildStudyPermission(trialKey, onReady = () => {}) {
  return {
    type: jsPsychHtmlButtonResponse,
    stimulus: '<div class="screen"><p id="permission-status" role="status">Preparing the next screen…</p><button id="permission-retry" type="button" class="jspsych-btn" hidden>Try again</button></div>',
    choices: [],
    data: { step: 'server_permission' },
    on_load() {
      const retry = document.getElementById('permission-retry');
      const prepare = async () => {
        retry.hidden = true;
        try {
          // Prevent progression until previous completed responses are confirmed.
          await flushStudyOutbox();
          const response = await fetch('/api/trial/begin', {
            method: 'POST', headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({ prolificID: window.PROLIFIC_ID, phase: window.EXPERIMENT_PHASE,
              trial_key: trialKey, session_token: window.STUDY_SESSION_TOKEN }),
          });
          const result = await response.json();
          if (!response.ok) throw new Error(result.error || 'Could not prepare the next trial.');
          onReady(result);
          if (result.ticket) studyTrialTickets[trialKey] = result.ticket;
          if (result.attention) studyAttentionContexts[trialKey] = result.attention;
          jsPsych.finishTrial({ trial_key: trialKey });
        } catch (error) {
          document.getElementById('permission-status').textContent = error.message + ' Check your connection; reload this page if another tab has progressed.';
          retry.hidden = false;
        }
      };
      retry.onclick = prepare;
      prepare();
    },
  };
}

function buildConsistencyTrial(buildTrial, questions, templateStimulus) {
  let selectedTrials = [];
  const permission = buildStudyPermission(experimentalTrialKey('consistency'), result => {
    selectedTrials = result.skipped ? [] : buildTrial(result.stimulus, questions, false);
  });
  // The timeline shape is known before the server selects the actual recording.
  const timeline = buildTrial(templateStimulus, questions, false).map((template, index) => ({
    ...template,
    stimulus: () => selectedTrials[index].stimulus,
    data: () => selectedTrials[index].data,
    on_load(...args) { return selectedTrials[index].on_load?.apply(this, args); },
    on_finish(data) { return selectedTrials[index].on_finish?.call(this, data); },
  }));
  return [permission, { timeline, conditional_function: () => selectedTrials.length > 0 }];
}

function buildBreakScreen() {
  return { type: jsPsychHtmlButtonResponse,
          stimulus: `<div class="screen"><h3>Time for a break</h3><p>Take a 2-minute break. Continue when you are ready.</p><p>Before continuing, put both earphones back in place, check that your surroundings are quiet, and return your attention to the recordings. Keep the calibrated volume unchanged.</p></div>`, choices: ['Continue when ready'] };
}


// Client-reported timing is separate from the server's authoritative minimum timer.
class StudyScreenTiming {
  constructor() { this.state = null; this.handlers = []; this.interval = null; }
  start(metadata = {}) {
    if (this.state) { this.checkpoint('interrupted'); this.finish(); }
    const now = performance.now();
    this.state = { id: crypto.randomUUID(), start: now, startedAt: new Date().toISOString(),
      metadata: { step: metadata.step || 'instruction', trialIndex: metadata.trialIndex,
        soundId: metadata.soundId, repeatOfTrialKey: metadata.repeatOfTrialKey,
        calibration_test: metadata.calibration_test, training: !!metadata.training },
      label: document.querySelector('#jspsych-content h2, #jspsych-content h3, #jspsych-content legend')?.textContent?.trim().slice(0, 200) || '',
      hiddenStart: document.hidden ? now : null, hiddenMs: 0, visibilityChanges: 0,
      first: null, last: null, questions: {}, interactions: [], omitted: 0 };
    const listen = (target, type, fn) => {
      target.addEventListener(type, fn, true); this.handlers.push([target, type, fn]);
    };
    for (const type of ['click','pointerdown','pointerup','keydown','input','change','focusin']) {
      listen(document, type, event => this.interaction(event));
    }
    listen(document, 'visibilitychange', () => {
      const state = this.state, at = performance.now(); if (!state) return;
      state.visibilityChanges++;
      if (document.hidden && state.hiddenStart === null) state.hiddenStart = at;
      else if (!document.hidden && state.hiddenStart !== null) { state.hiddenMs += at - state.hiddenStart; state.hiddenStart = null; }
      if (document.hidden) this.checkpoint('background');
    });
    listen(window, 'pagehide', () => this.checkpoint('pagehide'));
    this.interval = setInterval(() => this.checkpoint('periodic'), 15000);
  }
  interaction(event) {
    const s = this.state;
    if (!s || !event.target?.closest) return;
    const control = event.target.closest('button,input,textarea,select,[role="slider"]');
    if (!control || control.disabled) return;
    const tag = control.tagName.toLowerCase();
    const slider = control.type === 'range' || control.getAttribute('role') === 'slider';
    // No free-text keystrokes, entered text, clipboard contents or mouse trajectories.
    if (event.type === 'keydown' && !slider) return;
    const aliases = { heard:'audibilite_son', 'heard-A':'heard_sound_A', 'heard-B':'heard_sound_B',
      'emotion-marker-a':'Emotion_A', 'emotion-marker-b':'Emotion_B',
      'volume-reason':'volume_change_reason', 'general-feedback':'general_feedback',
      'footsteps-A':'audibilite_son_A', 'footsteps-B':'audibilite_son_B',
      'background-A':'heard_background_A', 'background-B':'heard_background_B' };
    const identifier = control.name || control.id || '';
    const buttonQuestion = s.metadata.step === 'attention' ? 'attention_number' : s.metadata.calibration_test === 'volume' ? 'calibration_volume' : 'screen_button';
    const question = control.dataset?.questionKey || aliases[identifier] || identifier || (tag === 'button' ? buttonQuestion : 'control');
    const at = Math.max(0, performance.now() - s.start);
    if (s.first === null) s.first = at;
    s.last = at;
    const q = s.questions[question] || (s.questions[question] = {
      first_interaction_ms: at, last_interaction_ms: at, first_focus_ms: null,
      first_change_ms: null, last_change_ms: null, interactions: 0 });
    q.last_interaction_ms = at; q.interactions++;
    if (event.type === 'focusin' && q.first_focus_ms === null) q.first_focus_ms = at;
    if (event.type === 'input' || event.type === 'change') {
      if (q.first_change_ms === null) q.first_change_ms = at;
      q.last_change_ms = at;
    }
    const item = { type: event.type, at_ms: at, question, control_id: control.id || null,
      control_type: slider ? 'slider' : tag === 'button' ? 'button' : control.type || tag };
    if (tag === 'button') item.button_label = (control.textContent || '').trim().slice(0, 120);
    if (s.interactions.length < 2000) s.interactions.push(item); else s.omitted++;
  }
  snapshot(complete = false) {
    const s = this.state; if (!s) return {};
    const end = performance.now(), duration = Math.max(0, end - s.start);
    const hidden = Math.min(duration, s.hiddenMs + (s.hiddenStart === null ? 0 : end - s.hiddenStart));
    return { screen_duration_ms: duration, timing_complete: complete,
      timing: { version: 1, client_reported: true, clock: 'performance.now', screen_id: s.id,
        screen_label: s.label, started_at: s.startedAt, measured_at: new Date().toISOString(),
        visible_duration_ms: duration - hidden, hidden_duration_ms: hidden,
        visibility_changes: s.visibilityChanges, first_interaction_ms: s.first,
        last_interaction_ms: s.last, questions: JSON.parse(JSON.stringify(s.questions)),
        interactions: s.interactions.map(item => ({...item})), omitted_interactions: s.omitted } };
  }
  checkpoint(reason) {
    if (!this.state || window.STUDY_COMPLETION_PREVIEW || !window.STUDY_SESSION_TOKEN || !window.ASSIGNED_USER_ID) return;
    const payload = { ...this.state.metadata, ...this.snapshot(),
      event_kind: 'timing_checkpoint', checkpoint_reason: reason, ...prolificStudyMetadata() };
    durableStudyPost('/api/event', { method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({event_id: crypto.randomUUID(), prolificID: window.PROLIFIC_ID,
        userID: window.ASSIGNED_USER_ID, phase: window.EXPERIMENT_PHASE,
        client_time: new Date().toISOString(), payload}) }).catch(showSavingStatus);
  }
  finish() {
    const result = this.snapshot(true);
    for (const [target, type, fn] of this.handlers) target.removeEventListener(type, fn, true);
    this.handlers = []; clearInterval(this.interval); this.interval = null; this.state = null;
    return result;
  }
}
const studyScreenTiming = new StudyScreenTiming();
function instrumentStudyTimeline(timeline) {
  for (const trial of timeline) {
    if (trial.timeline) { instrumentStudyTimeline(trial.timeline); continue; }
    const load = trial.on_load, finish = trial.on_finish;
    trial.on_load = function(...args) {
      const metadata = typeof trial.data === 'function' ? trial.data() : trial.data;
      studyScreenTiming.start(metadata || {});
      return load?.apply(this, args);
    };
    trial.on_finish = function(data) {
      Object.assign(data, studyScreenTiming.finish());
      return finish?.call(this, data);
    };
  }
  return timeline;
}

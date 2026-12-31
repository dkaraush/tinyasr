#!/usr/bin/env node
// tinyasr.js [options] FILE [OUTPUT]       stdout if OUTPUT is omitted
// tinyasr.js [options] DIR/ [OUTPUT_DIR/]  write STEM.txt and STEM.json
const fs = require('node:fs');
const path = require('node:path');
const {spawn, spawnSync} = require('node:child_process');
const {Worker, isMainThread, parentPort, workerData} = require('node:worker_threads');
const {once} = require('node:events');
const {homedir} = require('node:os');
const {gunzipSync} = require('node:zlib');

const {jobs, skipReason, transcript, replay, saveOutput} = require('./cli/transcript.mjs');
const speaker_model = require('./cli/diarize.cjs');

const audio = new Set(('aac aif aiff alac amr ape au caf flac m4a m4b mka '+
  'mp1 mp2 mp3 mp4 mpa mpeg mpg oga ogg opus wav wave weba webm wma').split(' '));
const rate = 16000;
const format = ['-map', '0:a:0', '-ac', '1', '-ar', ''+rate, '-f', 'f32le'];

function time(seconds){
  const pad = n=>(''+Math.floor(n)).padStart(2, '0');
  return pad(seconds/60)+':'+pad(seconds%60);
}

let prefix = '';

function progress_line({prefix, position, duration, msg, end}, width){
  const status = position==null ? msg :
    time(position)+(duration ? ' / '+time(duration) : '')+'  '+msg;
  const room = Math.max(prefix.indexOf(']')+2, width-status.length-3);
  if (!end && prefix.length>room+3)
    prefix = prefix.slice(0, room)+'…  ';
  return prefix+status;
}

function progress(msg, end=false, position=0, duration){
  const line = {prefix, position, duration, msg, end};
  if (parentPort)
    parentPort.postMessage(line);
  else
    console.error(progress_line(line, Infinity));
}

function completed({duration, elapsedSeconds}){
  return 'Done ('+(duration/elapsedSeconds).toFixed(2)+'x)';
}

function stdout(text){
  if (parentPort)
    parentPort.postMessage({text});
  else
    process.stdout.write(text);
}

// Draw progress and streamed text in order on the terminal thread.
function run_terminal(){
  const worker = new Worker(__filename, {argv: process.argv.slice(2),
    workerData: {terminal: !!process.stdout.isTTY}});
  let line;
  function draw(){
    if (line)
      process.stderr.write('\r\x1b[2K'+progress_line(line, (process.stderr.columns || 80)-1));
  }
  worker.on('message', event=>{
    const {text} = event;
    if (text!==undefined){
      // Clear the status line before printing speech on the same terminal.
      if (process.stdout.isTTY)
        process.stderr.write('\r\x1b[2K');
      process.stdout.write(text);
      if (process.stdout.isTTY){
        if (!text.endsWith('\n'))
          process.stderr.write('\n');
        draw();
      }
      return;
    }
    line = event;
    draw();
    if (line.end){
      process.stderr.write('\n');
      line = undefined;
    }
  });
  worker.on('exit', code=>{
    process.exitCode = code;
  });
}

// On machines without ffmpeg, use the browser build shipped with lif-os.
let ff;
async function decode_wasm(file){
  if (!ff){
    const core = path.join(homedir(), 'lif-os/public/System/ffmpeg/ffmpeg-core');
    if (!fs.existsSync(core+'.js'))
      throw Error('Install ffmpeg to decode audio');
    globalThis.self = {location: {href: core+'.js'}};
    try {
      ff = await require(core+'.js')({wasmBinary: fs.readFileSync(core+'.wasm')});
    } finally {
      delete globalThis.self;
    }
    ff.setProgress(({progress: fraction, time: us})=>{
      if (fraction>0 && fraction<=1)
        progress('Decoding audio '+Math.floor(100*fraction)+'%', false, us/1e6);
    });
  }
  const input = 'input'+path.extname(file);
  ff.FS.writeFile(input, fs.readFileSync(file));
  try {
    if (ff.exec('-v', 'error', '-i', input, ...format, 'output.pcm'))
      throw Error('Cannot decode audio');
    return ff.FS.readFile('output.pcm');
  } finally {
    ff.FS.unlink(input);
    if (ff.FS.analyzePath('output.pcm').exists)
      ff.FS.unlink('output.pcm');
    ff.reset();
  }
}

async function* decode(file){
  if (ff){
    yield await decode_wasm(file);
    return;
  }
  const proc = spawn('ffmpeg', ['-nostdin', '-v', 'error', '-i',
    path.resolve(file), ...format, 'pipe:1'], {stdio: ['ignore', 'pipe', 'inherit']});
  try {
    await once(proc, 'spawn');
  } catch(e){
    if (e.code!='ENOENT')
      throw e;
    yield await decode_wasm(file);
    return;
  }
  const done = once(proc, 'close');
  try {
    yield* proc.stdout;
    const [code] = await done;
    if (code!==0)
      throw Error('ffmpeg failed to decode audio');
  } finally {
    if (proc.exitCode===null)
      proc.kill();
  }
}

function speaker_count(arg){
  if (arg=='--speakers')
    return 2;
  if (!arg?.startsWith('--speakers='))
    return 0;
  const value = arg.slice('--speakers='.length);
  if (!/^\d+$/.test(value) || +value<2 || +value>2147483647)
    throw Error('Use --speakers or --speakers=N with an integer N of at least 2');
  return +value;
}

// Feed both models the same recording so their timestamps share an origin.
async function recording(chunks){
  const parts = [];
  let bytesRead = 0, second = 0;
  for await (const chunk of chunks){
    parts.push(chunk);
    bytesRead += chunk.length;
    const pos = Math.floor(bytesRead/(4*rate));
    if (!ff && pos>second){
      second = pos;
      progress('Decoding audio', false, pos);
    }
  }
  const bytes = parts.length==1 ? parts[0] : Buffer.concat(parts);
  if (!bytes.length || bytes.length%4)
    throw Error('Missing or incomplete decoded audio');
  return bytes;
}

// Preserve TinyASR's original words, including paragraph tokens. Recognition
// restarts its clock after leading silence skipped by language detection.
function word_window(raw, skipped){
  let text = '';
  const words = [];
  for (const w of raw){
    if (text && !text.endsWith('\n') && !w.join && !w.text.startsWith('\n'))
      text += ' ';
    const from = text.length;
    text += w.text;
    if (w.text.trim()){
      words.push({...w, from, to:text.length,
        start:w.start+skipped, end:w.end+skipped});
    }
  }
  return {text, raw, words, join:raw[0]?.join, start:words[0]?.start, end:words.at(-1)?.end};
}

function identify_speakers(diarizer, samples, duration, report=progress){
  // Sherpa finds speech across the recording before the first progress event.
  const status = detail=>report('Identifying speakers '+detail, false, 0, duration);
  status('0% (finding speech)');
  let lastPercent;
  return diarizer(samples, (done, total)=>{
    if (!total){
      status('(progress unavailable)');
      return 0;
    }
    const percent = Math.floor(100*done/total);
    if (percent!=lastPercent){
      status(percent+'%');
      lastPercent = percent;
    }
    return 0;
  });
}

// The same TinyLID, Silero VAD, TinyASR and paragraph models as the web app.
async function recognizer({speakers, engine, threads, beam, ann}, workers){
  const diarizer = speakers && speaker_model(speakers);
  if (speakers && !diarizer)
    throw Error('Run ./setup-speakers.sh first or pass --no-speakers');
  const dir = path.join(__dirname, 'models');
  const models = new Map();
  for (let name of fs.readdirSync(dir)){
    if (name.endsWith('.tzf.gz')){
      for (let lang of name.split('.')[0].split('-'))
        models.set(lang, name);
    }
  }
  // Some languages occur in several models. Match the web app's choices.
  models.set('en', 'en-ru-uk.tzf.gz');
  models.set('bn', 'bn.tzf.gz');
  models.set('fa', 'fa.tzf.gz');

  function load(name){
    return gunzipSync(fs.readFileSync(path.join(dir, name)));
  }
  const vad = load('silero_vad.onnx.gz'), para = load('tinypar.tpar.gz');
  const lid = load('tinylid.bin.gz');
  const native = path.join(__dirname, 'target/release/tinyasr.node');
  if (engine=='native' && !fs.existsSync(native))
    throw Error('Run ./cli/build-native.sh first');
  const api = engine=='native' ? require(native)(lid, vad, threads) :
    await require('./cli/wasm').create(lid, vad, threads, engine=='relaxed', workers);
  const candidates = Buffer.from([...models.keys()].join(',')+'\0');
  const capacity = 60*rate*4, pcm = Buffer.alloc(capacity);
  let loaded;
  return async function transcribe(file, write, start){
    let lang, used = 0, total = 0, skipped = 0, duration, last;
    const metadata = {file:path.basename(file), engine:'tinyasr', backend:engine,
      beam, threads, annotated:!!ann, diarization:diarizer ? 'sherpa-onnx' : null,
      requestedSpeakers:speakers, language:null};
    let result;
    function begin(){
      return transcript(metadata, segments, write, write==stdout && workerData?.terminal,
        write!=stdout);
    }
    function report(){
      const pos = skipped+api.position();
      if (pos==last)
        return;
      last = pos;
      let msg = 'Transcribing ('+lang+')';
      if (duration)
        msg += '  '+Math.min(99, Math.floor(100*pos/duration))+'%';
      progress(msg, false, pos, duration);
    }
    function drain(){
      let json;
      while (json = api.next()){
        report();
        result.add(word_window(JSON.parse(json), skipped));
      }
    }
    function push(){
      // Detect on the first minute containing speech. Skip leading silence.
      if (!lang){
        progress('Detecting language', false, skipped, duration);
        const detection = api.detect(pcm.subarray(0, used), candidates);
        // Accept a native module built before the probability field was added.
        const detected = typeof detection=='string' ? detection : detection.language;
        if (detected){
          const name = models.get(detected.split('-')[0]);
          if (loaded!=name){
            progress('Language '+detected+'  Loading '+name, false, skipped, duration);
            loaded = undefined;
            api.load(load(name), vad, para);
            loaded = name;
          }
          api.start(detected, beam);
          lang = detected;
          Object.assign(metadata, {language:lang, languageSource:'detected',
            languageProbability:detection.probability,
            model:name, skippedSeconds:skipped});
          result = begin();
          report();
        } else
          skipped += used/(4*rate);
      }
      if (lang){
        const step = 5*rate*4;
        for (let i = 0; i<used; i+=step){
          api.push(pcm.subarray(i, Math.min(i+step, used)));
          drain();
          report();
        }
      }
      used = 0;
    }
    let segments;
    try {
      let chunks = decode(file);
      if (diarizer){
        const bytes = await recording(chunks);
        duration = bytes.length/(4*rate);
        const samples = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length/4);
        segments = await identify_speakers(diarizer, samples, duration);
        chunks = [bytes];
      }
      for await (let bytes of chunks){
        if (!total && !duration){
          // The browser decoder returns the entire file. Native ffmpeg streams.
          duration = ff ? bytes.length/(4*rate) : Number(spawnSync('ffprobe',
            ['-v', 'error', '-show_entries', 'format=duration', '-of',
              'csv=p=0', path.resolve(file)], {encoding: 'utf8'}).stdout);
        }
        total += bytes.length;
        while (bytes.length){
          const n = Math.min(bytes.length, capacity-used);
          pcm.set(bytes.subarray(0, n), used);
          bytes = bytes.subarray(n);
          used += n;
          if (used==capacity)
            push();
        }
      }
      if (!total || total%4)
        throw Error('Missing or incomplete decoded audio');
      if (used)
        push();
      if (lang){
        api.finish();
        drain();
      }
      result ||= begin();
      return {...result.data, duration:total/(4*rate), samples:total/4,
        elapsedSeconds:(performance.now()-start)/1000};
    } finally {
      if (lang)
        api.close();
    }
  };
}

function options(args){
  let speakers = 2, threads, beam = 4, engine = 'native';
  let ann, json = false, list;
  while (args[0]?.startsWith('--') && args[0]!='--help'){
    const arg = args.shift();
    if (arg=='--')
      break;
    const count = speaker_count(arg);
    if (count)
      speakers = count;
    else if (arg=='--no-speakers')
      speakers = 0;
    else if (arg=='--json')
      json = true;
    else if (arg.startsWith('--list=') && arg.length>7)
      list = arg.slice(7);
    else if (arg=='--ann' || arg=='--no-ann')
      ann = arg=='--ann';
    else if (/^--engine=(native|wasm|relaxed)$/.test(arg))
      engine = arg.split('=')[1];
    else if (/^--threads=\d+$/.test(arg) && +arg.slice(10)>=1 && +arg.slice(10)<=128)
      threads = +arg.slice(10);
    else if (/^--beam=[14]$/.test(arg))
      beam = +arg.slice(7);
    else
      throw Error('Invalid option '+arg+' (see --help)');
  }
  threads ??= engine=='native' ? 2 : 1;
  return {speakers, engine, threads, beam, ann, json, list};
}

async function main(args){
  const config = options(args);
  const help = args[0]=='--help' || args[0]=='-h';
  if (help || (config.list ? args.length>1 : !args.length || args.length>2)){
    console.error('Usage: tinyasr.js [options] FILE [OUTPUT]\n'+
      '       tinyasr.js [options] DIR/ [OUTPUT_DIR/]\n'+
      '       tinyasr.js [options] --list=FILES [OUTPUT_DIR/]  (one audio path per line)\n'+
      'Options: --engine=wasm|relaxed|native --threads=N --beam=1|4\n'+
      'Defaults: --engine=native --threads=2 --beam=4\n'+
      'Run ./cli/build-native.sh once or use --engine=wasm.\n'+
      'Default --speakers=2. Use --speakers=N or --no-speakers.\n'+
      '--ann timestamps sentences. --json replays transcripts. --no-ann removes timestamps.\n'+
      'Run ./setup-speakers.sh once to install speaker models.');
    process.exitCode = help ? 0 : 1;
    return;
  }
  const [input, output] = config.list ? [undefined, args[0]] : args;
  const files = jobs({...config, input, output}, ext=>audio.has(ext.slice(1)));
  if (!files.length)
    return;
  const workers = [];
  try {
    await process_files(files, config, workers);
  } finally {
    await Promise.all(workers.map(w=>w.terminate()));
  }
}

async function process_files(files, config, workers){
  let transcribe;
  for (const [i, job] of files.entries()){
    const {file, dest} = job;
    prefix = '['+(i+1)+'/'+files.length+'] '+(config.list ? file : path.basename(file))+'  ';
    const started = performance.now();
    const skip = skipReason(job);
    if (skip!==undefined){
      if (skip) progress(skip, true, null);
      continue;
    }
    if (!config.json && !transcribe){
      progress('Loading TinyASR ('+config.engine+', '+config.threads+' threads, beam '+config.beam+')');
      transcribe = await recognizer(config, workers);
    }
    try {
      progress(config.json ? 'Replaying' : 'Decoding audio');
      const pieces = [];
      const write = dest ? text=>pieces.push(text) : stdout;
      const data = config.json ? replay(file, config, write) : await transcribe(file, write, started);
      if (dest)
        saveOutput(job, pieces, data);
      else
        stdout('\n');
      progress(config.json ? 'Replayed' : completed(data), true, data.duration);
    } catch(e){
      progress(e.message, true);
      process.exitCode = 1;
    }
  }
}

if (require.main!=module)
  module.exports = {speaker_count, word_window, options, progress_line, completed, identify_speakers};
else if (isMainThread && process.stderr.isTTY)
  run_terminal();
else {
  main(process.argv.slice(2)).catch(e=>{
    progress('tinyasr.js: '+e.message, true);
    process.exitCode = 1;
  });
}

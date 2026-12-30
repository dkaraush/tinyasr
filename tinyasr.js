#!/usr/bin/env node
// tinyasr.js [options] FILE [OUTPUT]       stdout if OUTPUT is omitted
// tinyasr.js [options] DIR/ [OUTPUT_DIR/]  append .txt to each audio filename
const fs = require('node:fs');
const path = require('node:path');
const {spawn, spawnSync} = require('node:child_process');
const {Worker, isMainThread, parentPort, workerData} = require('node:worker_threads');
const {once} = require('node:events');
const {homedir} = require('node:os');
const {gunzipSync} = require('node:zlib');

const audio = new Set(('aac aif aiff alac amr ape au caf flac m4a m4b mka '+
  'mp1 mp2 mp3 mp4 mpa mpeg mpg oga ogg opus wav wave weba webm wma').split(' '));
const rate = 16000;
const format = ['-map', '0:a:0', '-ac', '1', '-ar', ''+rate, '-f', 'f32le'];

function time(seconds){
  return Math.floor(seconds/60)+':'+String(Math.floor(seconds%60)).padStart(2, '0');
}

function progress(msg, end=false){
  if (parentPort)
    parentPort.postMessage({msg, end});
  else
    console.error(msg);
}

function stdout(text){
  if (parentPort)
    parentPort.postMessage({text});
  else
    process.stdout.write(text);
}

// Recognition runs synchronously in the worker. Keep the terminal clock
// running even during a long call to the model.
function run_terminal(){
  const worker = new Worker(__filename, {argv: process.argv.slice(2),
    workerData: {terminal: !!process.stdout.isTTY}});
  let line, started = Date.now();
  function draw(){
    if (line)
      process.stderr.write('\r\x1b[2K'+time((Date.now()-started)/1000)+'  '+line);
  }
  const timer = setInterval(draw, 1000);
  worker.on('message', ({msg, end, text})=>{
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
    line = msg;
    draw();
    if (end){
      process.stderr.write('\n');
      line = '';
      started = Date.now();
    }
  });
  worker.on('exit', code=>{
    clearInterval(timer);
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
    ff.setProgress(({progress: fraction})=>{
      if (fraction>0 && fraction<=1)
        progress('Decoding audio '+Math.floor(100*fraction)+'%');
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

function speaker_model(count){
  const dir = path.join(homedir(), '.cache/tinyasr');
  const addon = path.join(dir, 'node_modules/sherpa-onnx-node');
  const segmentation = path.join(dir, 'segmentation.onnx');
  const embedding = path.join(dir, 'embedding.onnx');
  if (![addon, segmentation, embedding].every(file=>fs.existsSync(file)))
    throw Error('Run '+path.join(__dirname, 'setup-speakers.sh')+' first');
  const {OfflineSpeakerDiarization} = require(addon);
  return new OfflineSpeakerDiarization({
    segmentation: {pyannote: {model: segmentation, windowShiftRatio: 0.1}},
    embedding: {model: embedding},
    clustering: {numClusters: count, threshold: 0.5},
    minDurationOn: 0.2, minDurationOff: 0.5,
  });
}

// Feed both models the same recording so their timestamps share an origin.
async function recording(chunks){
  const parts = [];
  for await (const chunk of chunks)
    parts.push(chunk);
  const bytes = parts.length==1 ? parts[0] : Buffer.concat(parts);
  if (!bytes.length || bytes.length%4)
    throw Error('Missing or incomplete decoded audio');
  return bytes;
}

// Keep the speaker and word spacing across TinyASR pieces. Times in the
// transcript start after any leading silence skipped by language detection.
function word_formatter(segments, lang, skipped=0, terminal=false){
  const labels = lang=='he' ? 'אבגדהוזחטיכלמנסעפצקרשת' : 'ABCDEFGHIJKLMNOPQRSTUVWXYZ';
  const ids = new Map();
  let current, first = 0, space = false, newline = '';
  segments?.sort((a, b)=>a.start-b.start);
  function speaker(start, end){
    // Prefer the greatest overlap, or the nearest segment in a gap.
    // When both people speak at once, keep the previous speaker on ties.
    while (first+1<segments.length && segments[first].end<start &&
      segments[first+1].end<start)
    {
      first++;
    }
    let best = -Infinity, id;
    for (let i = first; i<segments.length; i++){
      const s = segments[i];
      const score = Math.min(end, s.end)-Math.max(start, s.start);
      if (score>best || score==best && s.speaker==current){
        best = score;
        id = s.speaker;
      }
      if (s.start>end)
        break;
    }
    if (id==undefined)
      throw Error('No speaker found for the transcribed speech');
    if (!ids.has(id)){
      let label = '';
      for (let n = ids.size; n>=0; n = Math.floor(n/labels.length)-1)
        label = labels[n%labels.length]+label;
      ids.set(id, label);
    }
    return id;
  }
  return words=>{
    let piece = '';
    for (const word of words){
      if (segments){
        if (word.text.startsWith('\n')){
          newline = word.text;
          continue;
        }
        const id = speaker(word.start+skipped, word.end+skipped);
        // The terminal progress display puts each new piece on its own line.
        const new_line = terminal && !piece;
        if (current!=id || newline || new_line){
          if (current!=undefined && !new_line)
            piece += newline || '\n';
          piece += ids.get(id)+': ';
          current = id;
          newline = '';
          space = false;
        }
      }
      if (space && !word.join && !word.text.startsWith('\n'))
        piece += ' ';
      piece += word.text;
      space = !word.text.endsWith('\n');
    }
    return piece;
  };
}

// The same TinyLID, Silero VAD, TinyASR and paragraph models as the web app.
async function recognizer({speakers, engine, threads, beam}, workers){
  const diarizer = speakers && speaker_model(speakers);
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
  return async function transcribe(file, write){
    let lang, used = 0, total = 0, skipped = 0, duration, last;
    let format_words;
    function report(){
      const pos = skipped+api.position();
      if (pos==last)
        return;
      last = pos;
      let msg = 'Transcribing ('+lang+')  '+time(pos);
      if (duration)
        msg += ' / '+time(duration)+'  '+Math.min(99, Math.floor(100*pos/duration))+'%';
      progress(msg);
    }
    function drain(){
      let json;
      while (json = api.next()){
        report();
        const piece = format_words(JSON.parse(json));
        if (piece)
          write(piece);
      }
    }
    function push(){
      // Detect on the first minute containing speech. Skip leading silence.
      if (!lang){
        progress('Detecting language at '+time(skipped)+
          (duration ? ' / '+time(duration) : ''));
        const detected = api.detect(pcm.subarray(0, used), candidates);
        if (detected){
          const name = models.get(detected.split('-')[0]);
          if (loaded!=name){
            progress('Language '+detected+'  Loading '+name);
            loaded = undefined;
            api.load(load(name), vad, para);
            loaded = name;
          }
          api.start(detected, beam);
          lang = detected;
          format_words = word_formatter(segments, lang, skipped,
            write==stdout && workerData?.terminal);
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
        progress('Identifying '+speakers+' speakers  '+time(duration));
        segments = diarizer.process(new Float32Array(bytes.buffer,
          bytes.byteOffset, bytes.length/4));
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
      write('\n');
    } finally {
      if (lang)
        api.close();
    }
  };
}

function options(args){
  let speakers = 0, threads = 1, beam = 4, engine = 'wasm';
  while (args[0]?.startsWith('--') && args[0]!='--help'){
    const arg = args.shift();
    if (arg=='--')
      break;
    const count = speaker_count(arg);
    if (count)
      speakers = count;
    else if (/^--engine=(native|wasm|relaxed)$/.test(arg))
      engine = arg.split('=')[1];
    else if (/^--threads=\d+$/.test(arg) && +arg.slice(10)>=1 && +arg.slice(10)<=128)
      threads = +arg.slice(10);
    else if (/^--beam=[14]$/.test(arg))
      beam = +arg.slice(7);
    else
      throw Error('Invalid option '+arg+' (see --help)');
  }
  return {speakers, engine, threads, beam};
}

async function main(args){
  const config = options(args);
  const [input, output] = args;
  if (!input || args.length>2 || input=='--help' || input=='-h'){
    console.error('Usage: tinyasr.js [options] FILE [OUTPUT]\n'+
      '       tinyasr.js [options] DIR/ [OUTPUT_DIR/]\n'+
      'Options: --engine=wasm|relaxed|native --threads=N --beam=1|4\n'+
      'Run cli/build-native.sh once for --engine=native.\n'+
      'Use --speakers for two people, --speakers=3 for three, etc.\n'+
      'Run setup-speakers.sh once before using --speakers.');
    process.exitCode = input=='--help' || input=='-h' ? 0 : 1;
    return;
  }
  const batch = input.endsWith('/');
  if (output && output.endsWith('/')!=batch)
    throw Error('Use FILE [OUTPUT] or DIR/ [OUTPUT_DIR/]');
  if (!batch && fs.statSync(input).isDirectory())
    throw Error('Append / to the input directory');
  if (batch && output && !fs.statSync(output).isDirectory())
    throw Error('Output must be an existing directory');
  const files = batch ? fs.readdirSync(input, {withFileTypes: true})
    .filter(d=>d.isFile() && audio.has(path.extname(d.name).slice(1).toLowerCase()))
    .map(d=>path.join(input, d.name)) : [input];
  if (!files.length)
    return;
  const workers = [];
  try {
    progress('Loading TinyASR ('+config.engine+', '+config.threads+' threads, beam '+config.beam+')');
    const transcribe = await recognizer(config, workers);
    await process_files(transcribe, files, batch, input, output);
  } finally {
    await Promise.all(workers.map(w=>w.terminate()));
  }
}

async function process_files(transcribe, files, batch, input, output){
  for (const [i, file] of files.entries()){
    try {
      progress('['+(i+1)+'/'+files.length+'] '+path.basename(file)+'  Decoding audio');
      const dest = batch ? path.join(output || input, path.basename(file)+'.txt') : output;
      if (dest && fs.existsSync(dest)){
        const a = fs.statSync(file), b = fs.statSync(dest);
        if (a.dev==b.dev && a.ino==b.ino)
          throw Error('Input and output are the same file');
      }
      const pieces = [];
      await transcribe(file, dest ? text=>pieces.push(text) : stdout);
      if (dest)
        fs.writeFileSync(dest, pieces.join(''));
      progress('100%  Done  '+(dest || path.basename(file)), true);
    } catch(e){
      progress(file+': '+e.message, true);
      process.exitCode = 1;
    }
  }
}

if (require.main!=module)
  module.exports = {speaker_count, word_formatter, options};
else if (isMainThread && process.stderr.isTTY)
  run_terminal();
else {
  main(process.argv.slice(2)).catch(e=>{
    progress('tinyasr.js: '+e.message, true);
    process.exitCode = 1;
  });
}

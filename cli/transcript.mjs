// Shared by the two standalone CLIs. All times use the original audio clock.
import {existsSync, readFileSync, readdirSync, statSync, writeFileSync} from 'node:fs';
import {homedir} from 'node:os';
import {basename, dirname, extname, join, resolve} from 'node:path';

function expandHome(file){
  return file.startsWith('~/') ? join(homedir(), file.slice(2)) : file;
}

function listJobs(list, output, isAudio){
  const listOutputs = new Map();
  const lines = readFileSync(expandHome(list), 'utf8').replace(/^\uFEFF/, '').split(/\r\n?|\n/);
  return lines.filter(line=>line.trim()).map(line=>{
    const file = expandHome(line);
    const ext = extname(file);
    if (!isAudio(ext.toLowerCase()))
      return {file, listOutputs};
    const stem = join(output || dirname(file), basename(file, ext));
    return {file, dest:stem+'.txt', sidecar:stem+'.json', listOutputs};
  });
}

export function jobs({input, output, json, list}, isAudio){
  const batch = !!list || input?.endsWith('/');
  if (list && json)
    throw Error('--list expects audio files and cannot be combined with --json');
  if ((!list && !input) || output!==undefined && (!output || output.endsWith('/')!=batch))
    throw Error('Use FILE [OUTPUT], DIR/ [OUTPUT_DIR/] or --list=FILES [OUTPUT_DIR/]');
  if (!batch && statSync(input).isDirectory())
    throw Error('Append / to the input directory');
  if (batch && output && !statSync(output).isDirectory())
    throw Error('Output must be an existing directory');
  if (list)
    return listJobs(list, output, isAudio);
  const files = batch ? readdirSync(input, {withFileTypes:true})
    .filter(f=>f.isFile() && (json ? /\.json$/i.test(f.name) : isAudio(extname(f.name).toLowerCase())))
    .map(f=>join(input, f.name)) : [input];
  const paths = new Set();
  return files.map(file=>{
    const stem = basename(file, extname(file));
    const dest = batch ? join(output || input, stem+'.txt') : output;
    const sidecar = !json && dest ? dest.replace(/\.txt$/i, '')+'.json' : undefined;
    for (const path of [dest, sidecar].filter(Boolean)){
      if (paths.has(resolve(path)))
        throw Error('Multiple outputs would overwrite '+path);
      paths.add(resolve(path));
      if (existsSync(path)){
        const a = statSync(file), b = statSync(path);
        if (a.dev==b.dev && a.ino==b.ino)
          throw Error('Input and output are the same file');
        if (!b.isFile())
          throw Error('Expected an output file at '+path);
      }
    }
    return {file, dest, sidecar};
  });
}

// Check each entry when reached. Earlier recordings may have created its outputs.
export function skipReason({file, dest, sidecar, listOutputs}){
  if (!listOutputs)
    return dest && existsSync(dest) ? 'already done' : undefined;
  const source = statSync(file, {throwIfNoEntry:false});
  if (!source)
    return 'does not exist';
  if (!dest || !source.isFile())
    return /\.(txt|json)$/i.test(file) ? '' : 'not audio filename';
  const key = resolve(dest), previous = listOutputs.get(key);
  if (previous && previous!=resolve(file))
    return 'output already used by '+previous;
  let complete = true;
  for (const path of [dest, sidecar]){
    const out = statSync(path, {throwIfNoEntry:false});
    if (!out)
      complete = false;
    else if (!out.isFile())
      return 'expected an output file at '+path;
  }
  listOutputs.set(key, resolve(file));
  if (complete)
    return 'already done';
}

function clock(seconds){
  const n = Math.floor(seconds);
  const parts = [Math.floor(n/60)%60, n%60];
  if (n>=3600)
    parts.unshift(Math.floor(n/3600));
  return parts.map(x=>(''+x).padStart(2, '0')).join(':');
}

function label(language, speaker){
  const letters = language=='he' ? 'אבגדהוזחטיכלמנסעפצקרשת' : 'ABCDEFGHIJKLMNOPQRSTUVWXYZ';
  let s = '';
  for (let n = speaker; n>0; n = Math.floor((n-1)/letters.length))
    s = letters[(n-1)%letters.length]+s;
  return s;
}

// Preserve exact spacing when a line continues, including joined scripts.
export function renderer({language, annotated}, {ann=annotated, interactive=false}={}){
  let last, started = false;
  return rows=>{
    let out = '';
    for (const {text, speaker, start, separator} of rows){
      if (!text.trim()) continue;
      const fresh = interactive && !out;
      if (!started || fresh || ann || last!==speaker || separator?.includes('\n')){
        if (started && !fresh)
          out += separator?.includes('\n') ? separator : '\n';
        if (ann)
          out += '['+clock(start)+'] ';
        if (speaker)
          out += label(language, speaker)+': ';
      } else
        out += separator ?? ' ';
      out += text;
      started = true;
      last = speaker;
    }
    return out;
  };
}

// Match by greatest overlap, then nearest turn in a gap. Keep the previous
// voice on a tie. The detector's original IDs can start at zero or be sparse.
function speakerMatcher(turns){
  let first = 0, previous;
  return ({start, end})=>{
    while (first+1<turns.length && turns[first].end<start && turns[first+1].end<start)
      first++;
    let best = -Infinity, speaker;
    for (let i = first; i<turns.length; i++){
      const t = turns[i];
      const score = Math.min(end, t.end)-Math.max(start, t.start);
      if (score>best || score==best && t.speaker==previous){
        best = score;
        speaker = t.speaker;
      }
      if (t.start>end) break;
    }
    return previous = speaker;
  };
}

export function transcript(metadata, turns, write, interactive=false, save=true){
  const ids = new Map();
  const ordered = [...(turns || [])].sort((a, b)=>a.start-b.start);
  const normalized = ordered.map(t=>{
    if (!ids.has(t.speaker)) ids.set(t.speaker, ids.size+1);
    return {...t, rawSpeaker:t.speaker, speaker:ids.get(t.speaker)};
  });
  const data = {version:1, sampleRate:16000, ...metadata, speakerCount:ids.size,
    turns:normalized, wordSpeakers:[], segments:[], windows:[]};
  const match = speakerMatcher(normalized);
  const render = renderer(data, {interactive});
  const sentences = new Intl.Segmenter(undefined, {granularity:'sentence'});
  let pending = '';
  function add(window){
    const {text, words} = window;
    const rows = [];
    const index = data.windows.length;
    if (save) data.windows.push(window);
    // Split at sentence boundaries and changes of voice. Word offsets refer
    // to the exact UTF-16 text, including punctuation attached to a word.
    for (const word of words){
      word.speaker = match(word);
      if (word.speaker && !data.wordSpeakers.includes(word.speaker))
        data.wordSpeakers.push(word.speaker);
    }
    const fallback = words.length ? words[0].speaker : match(window);
    let i = 0;
    for (const {index:from, segment} of sentences.segment(text)){
      const end = from+segment.length;
      let a = from;
      do {
        const first = i;
        const speaker = words[i]?.from<end ? words[i].speaker : words[i-1]?.speaker ?? fallback;
        while (i<words.length && words[i].from<end && words[i].speaker===speaker)
          i++;
        let b = end;
        if (i<words.length && words[i].from<end){
          b = words[i].from;
          b -= text.slice(words[i-1].to, b).match(/[\p{Ps}\p{Pi}"'«„]*$/u)[0].length;
        }
        const raw = text.slice(a, b), content = raw.trim();
        if (content){
          const begin = a+raw.length-raw.trimStart().length;
          const part = words.slice(first, i).map(w=>({...w, text:text.slice(w.from,w.to),
            from:w.from-begin, to:w.to-begin}));
          const separator = pending+text.slice(a, begin);
          rows.push({text:content, start:part[0]?.start ?? window.start,
            end:part.at(-1)?.end ?? window.end, speaker, words:part, window:index,
            separator:separator || (a==0 && !window.join ? ' ' : '')});
          pending = raw.slice(raw.trimEnd().length);
        } else
          pending += raw;
        a = b;
      } while (a<end);
    }
    if (save) data.segments.push(...rows);
    const piece = render(rows);
    if (piece) write(piece);
  }
  return {data, add};
}

export function replay(file, options, write){
  const data = JSON.parse(readFileSync(file, 'utf8'));
  if (data?.version!==1 || !Array.isArray(data.segments) ||
    !data.segments.every(s=>typeof s?.text=='string' && Number.isFinite(s.start) &&
      (s.speaker==null || Number.isSafeInteger(s.speaker) && s.speaker>0)))
    throw Error('Expected a TinyASR transcript JSON file');
  const piece = renderer(data, options)(data.segments);
  if (piece) write(piece);
  return data;
}

export function saveOutput({dest, sidecar, listOutputs}, pieces, data){
  if (sidecar && (!listOutputs || !existsSync(sidecar))){
    const json = JSON.stringify(data, (key, value)=>ArrayBuffer.isView(value) ? Array.from(value) : value, 2);
    writeFileSync(sidecar, json+'\n');
  }
  if (!listOutputs || !existsSync(dest))
    writeFileSync(dest, pieces.join('')+'\n');
}

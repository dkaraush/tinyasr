import {test} from 'node:test';
import assert from 'node:assert/strict';
import {mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {once} from 'node:events';
import {Worker} from 'node:worker_threads';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {jobs, skipReason, transcript, replay, saveOutput} from '../cli/transcript.mjs';
import tinyasr from '../tinyasr.js';

test('directory input replaces extensions and JSON replay skips audio', t=>{
  const input = mkdtempSync(join(tmpdir(),'tinyasr-'))+'/';
  t.after(()=>rmSync(input, {recursive:true}));
  writeFileSync(input+'abc.m4a', '');
  const [job] = jobs({input}, ext=>ext=='.m4a');
  assert.equal(job.dest, input+'abc.txt');
  assert.equal(job.sidecar, input+'abc.json');
  const pieces = [];
  const result = transcript({language:'en', duration:4, annotated:true},
    [{speaker:0,start:0,end:4}], p=>pieces.push(p));
  result.add({text:'Hi! Bye.', start:0, end:4, words:[
    {from:0,to:2,start:0,end:1},{from:4,to:7,start:2,end:3},
  ]});
  saveOutput(job, pieces, result.data);
  const raw = readFileSync(job.sidecar, 'utf8');
  const list = jobs({input, json:true});
  assert.deepEqual(list, [{file:job.sidecar, dest:job.dest, sidecar:undefined}]);
  const render = ann=>{
    const out = [];
    replay(list[0].file, {ann}, p=>out.push(p));
    return out.join('');
  };
  assert.equal(render()+'\n', readFileSync(job.dest, 'utf8'));
  assert.equal(render(true), '[00:00] A: Hi!\n[00:02] A: Bye.');
  assert.equal(render(false), 'A: Hi! Bye.');
  assert.equal(readFileSync(job.sidecar, 'utf8'), raw);
  assert.throws(()=>jobs({input:job.sidecar, output:job.sidecar, json:true}), /same file/);
  writeFileSync(input+'abc.wav','');
  assert.throws(()=>jobs({input}, ext=>['.wav','.m4a'].includes(ext)), /overwrite/);
});

test('existing text skips model loading and replay continues to the next file', async t=>{
  const input = mkdtempSync(join(tmpdir(),'tinyasr-'))+'/';
  t.after(()=>rmSync(input, {recursive:true}));
  const run = async (...argv)=>{
    const messages = [];
    const worker = new Worker(new URL('../tinyasr.js', import.meta.url), {argv});
    worker.on('message', m=>messages.push(m));
    assert.deepEqual(await once(worker, 'exit'), [0]);
    return messages;
  };
  writeFileSync(input+'a.wav', 'invalid audio');
  writeFileSync(input+'a.txt', 'keep');
  const skipped = await run(input);
  assert.equal(skipped.length, 1);
  assert.equal(skipped[0].prefix, '[1/1] a.wav  ');
  assert.equal(skipped[0].msg, 'already done');
  assert.equal(skipped[0].end, true);
  assert.equal(tinyasr.progress_line(skipped[0], 80), '[1/1] a.wav  already done');
  writeFileSync(input+'a.json', 'invalid JSON');
  const list = input+'file list.txt';
  writeFileSync(input+'not audio.png', '');
  const names = ['a.mp3', 'not audio.png', 'a.txt', 'a.json', 'a.wav'];
  writeFileSync(list, '\uFEFF'+names.map(name=>input+name).join('\r\n\r\n')+'\r\n');
  const listed = await run('--list='+list);
  assert.deepEqual(listed.map(m=>m.msg), ['does not exist', 'not audio filename', 'already done']);
  assert.equal(listed[2].prefix, '[5/5] '+input+'a.wav  ');
  writeFileSync(input+'b.json', JSON.stringify({version:1, duration:233.01, segments:[{start:0, text:'Hi'}]}));
  const lines = (await run('--json', input)).filter(m=>m.end);
  assert.deepEqual(lines.map(m=>m.msg).sort(), ['Replayed', 'already done']);
  assert.equal(lines.find(m=>m.msg=='Replayed').position, 233.01);
  assert.equal(readFileSync(input+'a.txt', 'utf8'), 'keep');
  assert.equal(readFileSync(input+'b.txt', 'utf8'), 'Hi\n');
});

test('list processes repeated paths in order and preserves partial outputs', t=>{
  const dir = mkdtempSync(join(tmpdir(),'tinyasr-list-'))+'/';
  t.after(()=>rmSync(dir, {recursive:true}));
  const list = dir+'files.txt';
  const names = ['one.WAV','one.txt','one.WAV','two.wav','one.mp3'];
  writeFileSync(list, names.map(name=>dir+name).join('\n'));
  for (const name of ['one.WAV','two.wav','one.mp3'])
    writeFileSync(dir+name, '');
  writeFileSync(dir+'one.json', 'original JSON');
  writeFileSync(dir+'two.txt', 'original text');
  const files = jobs({list}, ext=>['.wav','.mp3'].includes(ext));
  const check = (i, reason)=>assert.equal(skipReason(files[i]), reason);
  check(0, undefined);
  saveOutput(files[0], ['new text'], {});
  check(1, '');
  check(2, 'already done');
  check(3, undefined);
  saveOutput(files[3], ['replacement'], {language:'en'});
  check(4, 'output already used by '+dir+'one.WAV');
  const read = name=>readFileSync(dir+name, 'utf8');
  assert.equal(read('one.txt'), 'new text\n');
  assert.equal(read('one.json'), 'original JSON');
  assert.equal(read('two.txt'), 'original text');
  assert.equal(JSON.parse(read('two.json')).language, 'en');
  assert.throws(()=>jobs({list, json:true}), /--json/);
});

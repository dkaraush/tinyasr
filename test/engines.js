const assert = require('node:assert/strict');
const {test} = require('node:test');
const {options, progress_line, completed, identify_speakers} = require('../tinyasr.js');

test('engine selection leaves filenames intact', ()=>{
  const t = (flags, expected)=>{
    const args = [...flags, 'audio/', 'out/'];
    assert.deepEqual(options(args), {engine:'native', threads:2, beam:4, speakers:2,
      ann:undefined, json:false, list:undefined, ...expected});
    assert.deepEqual(args, ['audio/', 'out/']);
  };
  t([], {});
  t(['--speakers'], {});
  t(['--speakers=2'], {});
  t(['--list=audio list.txt'], {list:'audio list.txt'});
  t(['--ann', '--json'], {ann:true, json:true});
  t(['--no-speakers'], {speakers:0});
  t(['--beam=1'], {beam:1});
  t(['--threads=3', '--engine=native'], {threads:3});
  t(['--engine=wasm'], {engine:'wasm', threads:1});
  t(['--engine=relaxed'], {engine:'relaxed', threads:1});
  t(['--engine=relaxed', '--speakers', '--threads=4'],
    {engine:'relaxed', speakers:2, threads:4});
  t(['--beam=4', '--speakers=3'], {speakers:3});
});

test('invalid flags fail before reading the recording', ()=>{
  const t = flag=>assert.throws(()=>options([flag, 'file']), /Invalid option/);
  t('--engine=unknown');
  t('--threads=0');
  t('--threads=1.2');
  t('--threads=129');
  t('--beam=2');
  t('--list=');
});

test('file status includes the batch index, audio position and real-time speed', ()=>{
  const prefix = '[1/198] abc.m4d  ';
  const t = (duration, elapsedSeconds, expected)=>{
    const msg = completed({duration, elapsedSeconds});
    assert.equal(progress_line({prefix, msg, end:true, position:duration}, 80),
      prefix+expected);
  };
  t(28.96, 16.79, '00:28  Done (1.72x)');
  t(233.01, 75.76, '03:53  Done (3.08x)');
  t(5.4, 10, '00:05  Done (0.54x)');
  const line = {prefix, msg:'Transcribing (he)', position:75.76, duration:233.01};
  assert.equal(progress_line(line, 80), prefix+'01:15 / 03:53  Transcribing (he)');
  assert.equal(progress_line({...line, position:3600, duration:undefined}, 80),
    prefix+'60:00  Transcribing (he)');
});

test('speaker progress keeps the recording length visible before and during callbacks', ()=>{
  const prefix = '[25/188] call.m4a  ';
  const lines = [];
  const report = (msg, end, position, duration)=>
    lines.push(progress_line({prefix, position, duration, msg, end}, 80));
  const diarizer = (samples, update)=>{
    assert.equal(lines.length, 1);
    for (const done of [850, 851, 1000])
      assert.equal(update(done, 1000), 0);
  };
  identify_speakers(diarizer, [], 1460, report);
  assert.deepEqual(lines, ['0% (finding speech)', '85%', '100%'].map(status=>
    prefix+'00:00 / 24:20  Identifying speakers '+status));
});

const assert = require('node:assert/strict');
const {test} = require('node:test');
const {options} = require('../tinyasr.js');

test('engine selection leaves filenames intact', ()=>{
  const t = (flags, expected)=>{
    const args = [...flags, 'audio/', 'out/'];
    assert.deepEqual(options(args), {engine:'wasm', threads:1, beam:4, speakers:0, ...expected});
    assert.deepEqual(args, ['audio/', 'out/']);
  };
  t([], {});
  t(['--threads=2', '--beam=1', '--engine=native'], {engine:'native', threads:2, beam:1});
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
});

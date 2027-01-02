const assert = require('node:assert/strict');
const {test} = require('node:test');
const {speaker_count, word_window} = require('../tinyasr.js');

const {transcript} = require('../cli/transcript.mjs');
function word_formatter(turns, language, skipped=0, interactive=false){
  let text;
  const result = transcript({language}, turns, s=>text=s, interactive);
  return raw=>{
    text = '';
    result.add(word_window(raw, skipped));
    return text;
  };
}

const word = (text, start, end=start+0.2)=>({text, start, end});
const turns = [
  {start: 0, end: 2, speaker: 1},
  {start: 3, end: 5, speaker: 0},
  {start: 5, end: 7, speaker: 1},
];

test('optional speaker count', ()=>{
  let t = (arg, expected)=>assert.equal(speaker_count(arg), expected);
  t('file.m4a', 0);
  t('--speakers', 2);
  t('--speakers=2', 2);
  t('--speakers=3', 3);
  t('--speakers=10', 10);
  t = value=>assert.throws(()=>speaker_count('--speakers='+value), /integer/);
  t('');
  t('1');
  t('3.2');
  t('two');
});

test('three voices in order of appearance', ()=>{
  let t = (lang, expected)=>{
    const format = word_formatter([...turns, {start: 8, end: 10, speaker: 2}], lang);
    assert.equal(format([word('1', 0), word('2', 3), word('3', 8)]), expected);
  };
  t('he', 'א: 1\nב: 2\nג: 3');
  t('en', 'A: 1\nB: 2\nC: 3');
});

test('speaker labels persist across pieces and reset for each file', ()=>{
  const t = (lang, a, b)=>{
    const format = word_formatter(turns, lang);
    assert.equal(format([word('one', 0)]), a+': one');
    assert.equal(format([word('two', 1), word('three', 3)]),
      ' two\n'+b+': three');
    assert.equal(format([word('four', 6)]), '\n'+a+': four');
  };
  t('he', 'א', 'ב');
  t('en', 'A', 'B');
  t('es', 'A', 'B');
});

test('Hebrew paragraphs, including a switch at a line break', ()=>{
  const format = word_formatter(turns, 'he');
  const newline = {text: '\n', join: true};
  assert.equal(format([word('שלום', 0), newline, word('מה', 1),
    word('שלומך?', 1.3), newline]), 'א: שלום\nא: מה שלומך?');
  assert.equal(format([word('טוב', 3)]), '\nב: טוב');
});

test('a new terminal line repeats the label on a continuing turn', ()=>{
  const format = word_formatter(turns, 'he', 0, true);
  assert.equal(format([word('שלום', 0)]), 'א: שלום');
  assert.equal(format([word('שוב', 1)]), 'א: שוב');
  assert.equal(format([word('היי', 3)]), 'ב: היי');
});

test('timestamp offset, nearest speaker in gaps and overlapping voices', ()=>{
  const format = word_formatter([
    {start: 60, end: 62, speaker: 0},
    {start: 61, end: 63, speaker: 1},
    {start: 64, end: 65, speaker: 0},
  ], 'en', 60);
  assert.equal(format([word('one', 0), word('two', 1.1), word('three', 1.9, 2.5),
    word('four', 3.7)]), 'A: one two\nB: three\nA: four');
});

test('ordinary transcription preserves joined words, line breaks and spacing', ()=>{
  const format = word_formatter();
  assert.equal(format([{text: 'a'}, {text: 'b', join: true}]), 'ab');
  assert.equal(format([{text: 'c'}, {text: '\n\n'}, {text: 'd'}]), ' c\n\nd');
});

test('annotated Hebrew retains raw words and absolute times', ()=>{
  let text;
  const result = transcript({language:'he', annotated:true}, [
    {speaker:5, start:60, end:63}, {speaker:0, start:63, end:66},
  ], s=>text=s);
  const raw = [word('שלום.', 0), word('מה', 1), word('שלומך?', 2), word('טוב.', 4)];
  result.add(word_window(raw, 60));
  assert.equal(text, '[01:00] א: שלום.\n[01:01] א: מה שלומך?\n[01:04] ב: טוב.');
  assert.deepEqual(result.data.windows[0].raw, raw);
  assert.deepEqual(result.data.segments.flatMap(s=>s.words.map(w=>[w.start,w.speaker])),
    [[60,1],[61,1],[62,1],[64,2]]);
});

test('a second voice heard only in overlap need not own any words', ()=>{
  const result = transcript({language:'en'}, [
    {speaker:4, start:0, end:5}, {speaker:3, start:1, end:2},
  ], ()=>{});
  result.add(word_window([word('one', 0), word('two', 1), word('three', 3)], 0));
  assert.equal(result.data.speakerCount, 2);
  assert.deepEqual(result.data.wordSpeakers, [1]);
});

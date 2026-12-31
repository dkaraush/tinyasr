// The same shared-memory task protocol as web/index.html, using Node workers.
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const {Worker, workerData, parentPort} = require('node:worker_threads');
const now = ()=>performance.now()/1000;
const spin = 2000;

// ctl holds the generation, task count, next index, completed helpers,
// task pointer and context. The calling thread also takes work.
function run(x, ctl){
  const n = ctl[1], task = ctl[4], ctx = ctl[5];
  for (;;){
    const i = Atomics.add(ctl, 2, 1);
    if (i>=n)
      return;
    x.tinyasr_web_task(task, ctx, i);
  }
}

function helper({mod, memory, top, tls, ctl}){
  const x = new WebAssembly.Instance(mod, {env: {memory, now,
    parallel_for(){ throw Error('Nested TinyASR task'); }}}).exports;
  x.__stack_pointer.value = top;
  x.__wasm_init_tls(tls);
  parentPort.postMessage('ready');
  let seen = 0;
  for (;;){
    for (let i = 0; Atomics.load(ctl, 0)==seen; i++){
      if (i>spin)
        Atomics.wait(ctl, 0, seen);
    }
    seen = Atomics.load(ctl, 0);
    run(x, ctl);
    Atomics.add(ctl, 3, 1);
    Atomics.notify(ctl, 3);
  }
}

if (workerData?.mod)
  helper(workerData);

async function instantiate(mod, threads, workers){
  if (threads==1){
    const x = new WebAssembly.Instance(mod, {env: {now}}).exports;
    return {x, memory: x.memory};
  }
  const memory = new WebAssembly.Memory({initial: 1024, maximum: 16384, shared: true});
  const ctl = new Int32Array(new SharedArrayBuffer(64));
  const x = new WebAssembly.Instance(mod, {env: {memory, now, parallel_for}}).exports;
  function parallel_for(n, task, ctx){
    ctl[1] = n;
    ctl[4] = task;
    ctl[5] = ctx;
    Atomics.store(ctl, 2, 0);
    Atomics.store(ctl, 3, 0);
    Atomics.add(ctl, 0, 1);
    Atomics.notify(ctl, 0);
    run(x, ctl);
    for (let i = 0, done; (done = Atomics.load(ctl, 3))<threads-1; i++){
      if (i>spin && Atomics.wait(ctl, 3, done, 30000)=='timed-out')
        throw Error('TinyASR worker timed out');
    }
  }
  const stack = 1<<20;
  await Promise.all(Array.from({length: threads-1}, ()=>new Promise((resolve, reject)=>{
    const top = x.tinyasr_alloc(stack)+stack, tls = x.tinyasr_alloc(x.__tls_size.value);
    const worker = new Worker(__filename, {workerData: {mod, memory, ctl, top, tls}});
    workers.push(worker);
    worker.once('error', reject);
    worker.once('message', resolve);
  })));
  return {x, memory};
}

async function create(lid, vad, threads, relaxed, workers){
  const name = 'tinyasr'+(threads>1 ? '-mt' : '')+(relaxed ? '-relaxed' : '');
  const mod = new WebAssembly.Module(readFileSync(join(__dirname, '../web/'+name+'.wasm')));
  const {x, memory} = await instantiate(mod, threads, workers);
  function put(bytes){
    const ptr = x.tinyasr_alloc(bytes.length);
    new Uint8Array(memory.buffer, ptr, bytes.length).set(bytes);
    return ptr;
  }
  function str(ptr){
    const buf = Buffer.from(memory.buffer);
    return buf.toString('utf8', ptr, buf.indexOf(0, ptr));
  }
  function with_bytes(bytes, fn){
    const ptr = put(bytes);
    try {
      return fn(ptr, bytes.length);
    } finally {
      x.tinyasr_dealloc(ptr, bytes.length);
    }
  }
  const detector = with_bytes(lid, x.tinylid_load);
  const vad_ptr = put(vad);
  if (!detector || x.tinylid_set_vad(detector, vad_ptr, vad.length))
    throw Error('Cannot load language detector');
  if (threads>1)
    x.tinylid_set_parallel_for(detector, x.tinyasr_web_parallel_for(), 0, threads);
  const lang = x.tinyasr_alloc(32), err = x.tinyasr_alloc(512);
  const probability = x.tinyasr_alloc(4);
  const pcm = x.tinyasr_alloc(60*16000*4);
  let model, file;
  return {
    detect(bytes, candidates){
      new Uint8Array(memory.buffer, pcm, bytes.length).set(bytes);
      const found = with_bytes(candidates, p=>
        x.tinylid_detect(detector, pcm, bytes.length/4, p, lang, 32, probability));
      if (found<0)
        throw Error('Language detection failed');
      return {language:found ? str(lang) : '',
        probability:new Float32Array(memory.buffer, probability, 1)[0]};
    },
    load(bytes, vad, para){
      if (model)
        x.tinyasr_free(model);
      model = with_bytes(bytes, (p, n)=>x.tinyasr_load(p, n, vad_ptr, vad.length, err, 512));
      if (!model || !with_bytes(para, (p, n)=>x.tinyasr_set_para(model, p, n, err, 512)))
        throw Error(str(err));
      if (threads>1)
        x.tinyasr_set_parallel_for(model, x.tinyasr_web_parallel_for(), 0, threads);
    },
    start(language, beam){
      file = with_bytes(Buffer.from(language+'\0'), p=>
        x.tinyasr_file_new(model, p, beam, err, 512));
      if (!file)
        throw Error(str(err));
    },
    push(bytes){
      new Uint8Array(memory.buffer, pcm, bytes.length).set(bytes);
      x.tinyasr_file_push(file, pcm, bytes.length/4);
    },
    next(){
      const p = x.tinyasr_file_next(file);
      if (p)
        return str(p);
    },
    position: ()=>x.tinyasr_file_position(file),
    finish: ()=>x.tinyasr_file_finish(file),
    close: ()=>x.tinyasr_file_free(file),
  };
}

module.exports = {create};

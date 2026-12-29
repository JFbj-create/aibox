import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { mkdtempSync, mkdirSync, writeFileSync, readFileSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { setTimeout as delay } from 'node:timers/promises';
import { createNativeControl } from '../server/basalt-control.mjs';
import { basaltFixture } from './helpers/local-basalt.mjs';
import {createServer} from 'node:net';

async function availableTestPort(){
 const server=createServer();await new Promise((resolve,reject)=>{server.once('error',reject);server.listen(0,'127.0.0.1',resolve);});
 const port=server.address().port;await new Promise(resolve=>server.close(resolve));return port;
}

test('a model requiring 128K never accepts a fast 32K elastic KV candidate and can release draft memory first',async t=>{
 const directory=mkdtempSync(join(tmpdir(),'basalt-capacity-recovery-'));
 const port=await availableTestPort();
 const source=join(directory,'model.basalt'),exe=join(directory,'basalt.exe');
 basaltFixture(source,{context:131072,draftModes:['mtp']});writeFileSync(exe,'fixture');
 writeFileSync(join(directory,'basalt-models.json'),JSON.stringify({engine:exe,preferences:{modelPort:port},models:[{
  id:'capacity-model',alias:'capacity-alias',name:'capacity model',path:source,format:'basalt',architecture:'qwen4exp',
  max_context:131072,contextExplicit:true,kv:'nvfp4',spec:8,autotune_kv_min_bits:4,autotune_min_context:131072,
 }]}));
 let child,current=[],benchmarks=0;const launches=[];
 const value=flag=>current[current.indexOf(flag)+1];
 const control=createNativeControl({directory,modelsDirectory:()=>directory,
  runCommand:async()=>{throw Error('fixture has no command runner');},
  spawnProcess:(_exe,args)=>{current=args;launches.push(args);child=new EventEmitter();child.exitCode=null;return child;},
  fetcher:async url=>{
   if(!current.length)throw Error('fixture not started');
   if(url.endsWith('/health')){child.exitCode=0;return Response.json({ok:true});}
   if(url.endsWith('/metrics'))return Response.json({engine:{model:'capacity-alias',version:'0.11.0',max_context:131072,kv_resident:Number(value('--kv-resident'))||0,
    kv_room:'cuda0:1000000000:'+(Number(value('--spec'))>=2?32768:131072)},live:{state:'idle'},requests:[]});
   if(url.endsWith('/v1/chat/completions')){
    assert.ok(Number(value('--spec'))<2||Number(value('--kv-resident'))>0,'insufficient elastic KV must be rejected before benchmarking');
    benchmarks++;return Response.json({usage:{prompt_tokens:1000,completion_tokens:128},timings:{prompt_n:1000,prompt_ms:1000,predicted_ms:2000}});
   }
   throw Error('unexpected fixture endpoint '+new URL(url).pathname);
  },
 });
 t.after(async()=>{if(child)child.exitCode=0;await control.close();rmSync(directory,{recursive:true,force:true});});
 await control.refresh();control.operation('autotune',{model:'capacity-model',engine:'basalt',context:131072,vision:'no'});
 for(let n=0;n<2000&&control.state().jobs.at(-1).state==='running';n++)await delay(10);
 const job=control.state().jobs.at(-1);assert.equal(job.state,'done',job.error);
 assert.equal(job.result.baselineRecovery.values.spec,0);assert.ok(benchmarks>0);
 assert.ok(launches.some(args=>args[args.indexOf('--spec')+1]==='0'));
 const saved=JSON.parse(readFileSync(join(directory,'basalt-models.json'),'utf8')).models[0];
 assert.equal(saved.max_context,131072);assert.equal(saved.kv,'nvfp4');assert.equal(saved.autotune_min_context,131072);
});

test('Basalt recovers a KV-starved baseline at step 2 and resumes a failed recheck without rerunning discovery', async t => {
  const directory = mkdtempSync(join(tmpdir(), 'basalt-tune-kv-recovery-'));
  const port=await availableTestPort();
  const source = join(directory, 'model.basalt'), exe = join(directory, 'basalt.exe');
  basaltFixture(source, { context: 131072 }); writeFileSync(exe, 'fixture');
  writeFileSync(join(directory, 'basalt-models.json'), JSON.stringify({ models: [], engine: exe, preferences: {modelPort:port} }));
  let control, child, current = [], first = true, retrying = false; const launches = [], steps = [];
  control = createNativeControl({ directory, changed: state => {
    const step = state.jobs.at(-1)?.progress?.step; if (step && steps.at(-1) !== step) steps.push(step);
  }, spawnProcess: (_exe, args) => { current = args; launches.push(args); child = new EventEmitter(); child.exitCode = null; return child; }, fetcher: async (url) => {
    if (!current.length) throw new Error('not started');
    if (url.endsWith('/health')) return Response.json({ ok: true });
    if (url.endsWith('/metrics')) return Response.json({ engine: { model: current[current.indexOf('--alias') + 1], max_context: 131072, version: '0.11.0' }, live: { state: 'idle' }, requests: [] });
    if (url.endsWith('/v1/chat/completions')) {
      child.exitCode = 0;
      if (first) { first = false; throw new Error('request exceeds the context window: context the KV pool has room for (elastic KV: expert cache below reserve)'); }
      const job = control.state().jobs.at(-1);
      if (!retrying && job.progress.step === 4 && job.progress.current.startsWith('当前设置')) throw new Error('fixture: baseline recheck interrupted');
      return Response.json({ usage: { prompt_tokens: 1000, completion_tokens: 128 }, timings: { prompt_n: 1000, prompt_ms: 1000, predicted_ms: 2000 } });
    }
    throw new Error('unexpected fixture endpoint');
  } });
  t.after(async () => { if (child) child.exitCode = 0; await control.close(); rmSync(directory, { recursive: true, force: true }); });
  await control.refresh(); const model = control.importModel(source);
  const options = { model: model.id, engine: 'basalt', context: 131072, vision: 'no' };
  control.operation('autotune', options);
  const finish = async () => { for (let i = 0; i < 2000 && control.state().jobs.at(-1).state === 'running'; i++) await delay(10); return control.state().jobs.at(-1); };
  const failed = await finish(); assert.equal(failed.state, 'error', failed.error || JSON.stringify({ summary: failed.summary, progress: failed.progress?.text, current: failed.progress?.current, launches: launches.length })); assert.equal(failed.canResume, true);
  assert.equal(failed.baselineRecovery.values.prefill, 256);
  const recoveryLaunch = launches[1];
  assert.equal(recoveryLaunch[recoveryLaunch.indexOf('--kv-pool') + 1], '16384');
  assert.equal(recoveryLaunch[recoveryLaunch.indexOf('--prefill') + 1], '256');
  retrying = true; const start = launches.length;
  control.operation('autotune', { ...options, resumeFrom: failed.id });
  const done = await finish(); assert.equal(done.state, 'done', done.error);
  assert.equal(done.result.candidates.length, 15); assert.ok(done.result.baselineRecovery);
  assert.equal(launches.length - start, 4 + done.result.dailyValidations.length * 4 + 1);
  const saved = JSON.parse(readFileSync(join(directory, 'basalt-models.json'), 'utf8')).models[0];
  assert.equal(saved.kv_pool, 16384); assert.equal(saved.prefill, 256); assert.equal(saved.max_context, 131072);
  assert.deepEqual(steps.slice(-5), [1, 2, 3, 4, 5]);
});

import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, readFileSync, writeFileSync, writeSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { EventEmitter } from 'node:events';
import { createNativeControl } from '../server/basalt-control.mjs';
import { preparedStrataLauncher } from '../server/basalt-engines.mjs';
import { strataPromptMemoryRecovery } from '../server/basalt-memory.mjs';
import { ggufFixture } from './helpers/local-gguf.mjs';

const failure = chunk => `strata serve: prefill: device buffers for a chunk of ${chunk} tokens do not fit (0 of 8123 MiB free at the failure; 638 MiB taken, the failing buffer wanted 512 MiB)\nstrata serve: the GPU has too little free VRAM for the prompt path: turn images off or read prompts in smaller chunks (--prefill 512)`;
const value = (args, name) => args[args.indexOf(name) + 1];

test('Strata recovery prices measured scratch first, then reduces chunks, with a fixed retry bound', () => {
  assert.deepEqual(strataPromptMemoryRecovery(failure(512), { vramReserve: 384 }), { vramReserve: 1536 });
  assert.deepEqual(strataPromptMemoryRecovery(failure(512), { vramReserve: 1536 }, 1), { vramReserve: 1536, prefill: 256 });
  assert.deepEqual(strataPromptMemoryRecovery(failure(256), { vramReserve: 1536, prefill: 256 }, 2), { vramReserve: 1536, prefill: 128 });
  assert.deepEqual(strataPromptMemoryRecovery(failure(512), { vramReserve: 4096, prefill: 512 }), { vramReserve: 4096, prefill: 256 });
  assert.equal(strataPromptMemoryRecovery(failure(128), {}, 3), null);
  for (const text of ['CUDA out of memory', 'unknown option --prefill', 'missing tensor', failure(512).split('\n')[0]]) assert.equal(strataPromptMemoryRecovery(text), null);
});

async function setup(t, { failCount = 1, persist = true } = {}) {
  const root = mkdtempSync(join(tmpdir(), 'basalt-strata-memory-'));
  const path = join(root, 'model.gguf'), exe = join(root, 'strata.exe'), tokenizer = join(root, 'tokenizer'), configPath = join(root, 'Strata-config.json');
  ggufFixture(path, { arch: 'qwen4exp', context: 1048576 }); mkdirSync(tokenizer); writeFileSync(exe, 'fixture');
  const original = JSON.stringify({ exe, tokenizer, arch: 'qwen4exp', args: ['--pack', tokenizer, '--native', path, '--prefill', '512', '--vram-reserve-mib', '384', '--kv', 'fp8', '--kv-resident', '8192', '--spec', '7', '--max-context', '32768'], qwen4_mtp: join(root, 'mtp'), drafting: 'mtp' });
  writeFileSync(configPath, original);
  const starts = [], children = [];
  const control = createNativeControl({ directory: join(root, 'profile'), hardwareProbe: () => [],
    launchStrata: (model, options, directory, executable) => preparedStrataLauncher(model, options, directory, executable, { root, python: exe }),
    spawnProcess: (_program, args, options) => {
      const prepared = JSON.parse(readFileSync(value(args, '--config'), 'utf8')); starts.push(prepared);
      const child = new EventEmitter(); child.exitCode = starts.length <= failCount ? 1 : null; children.push(child);
      if (child.exitCode === 1) writeSync(options.stdio[2], failure(value(prepared.args, '--prefill')));
      return child;
    },
    fetcher: async url => {
      if (url.endsWith('/v1/models')) return Response.json({ data: [{ id: 'fixture' }] });
      return Response.json({ engine: { model: 'fixture', max_context: 1048576 }, live: { state: 'idle' }, requests: [] });
    },
  });
  t.after(async () => { for (const child of children) child.exitCode = 0; await control.close(); rmSync(root, { recursive: true, force: true }); });
  await control.refresh(); const model = control.importModel(path);
  assert.ok(model.strataConfig, 'fixture must take the actual prepared-Strata path');
  control.engineManager.save('strata', { executable: exe });
  control.saveModelEngine(model.id, { engine: 'strata', options: { prefill: 512, vramReserve: 384, kv: 'fp8', spec: 7 } });
  const job = control.operation('load', { model: model.id, engine: 'strata', context: 1048576, parallel: 2, vision: 'no', persist });
  for (let n = 0; n < 400 && control.state().jobs.find(j => j.id === job.id)?.state === 'running'; n++) await new Promise(resolve => setTimeout(resolve, 10));
  const outcome = control.state().jobs.find(j => j.id === job.id);
  return { control, model, starts, original, configPath, outcome };
}

test('actual Strata load branch retries prepared configs with more scratch and persists only successful recovery', async t => {
  const { control, model, starts, original, configPath, outcome } = await setup(t);
  assert.equal(outcome.state, 'done', outcome.error); assert.equal(starts.length, 2);
  assert.equal(value(starts[0].args, '--vram-reserve-mib'), '384');
  assert.equal(value(starts[1].args, '--vram-reserve-mib'), '1536');
  for (const config of starts) {
    for (const [flag, expected] of [['--prefill', '512'], ['--max-context', '1048576'], ['--kv', 'fp8'], ['--spec', '7'], ['--kv-resident', '8192']]) assert.equal(value(config.args, flag), expected);
    assert.equal(config.parallel, 2); assert.deepEqual(config.user_args, config.args);
  }
  const saved = control.models().find(m => m.id === model.id);
  assert.equal(saved.engineOptions.strata.vramReserve, 1536); assert.equal(saved.max_context, 1048576);
  assert.equal(readFileSync(configPath, 'utf8'), original, 'never overwrite the upstream model config');
  assert.equal(control.state().instances[0].memoryRecovery.attempts, 1);
});

test('Strata recovery eventually reduces prefill, stops after three retries and never saves failed settings', async t => {
  const { control, model, starts, outcome } = await setup(t, { failCount: 9 });
  assert.equal(outcome.state, 'error'); assert.match(outcome.error, /device buffers/); assert.equal(starts.length, 4);
  assert.deepEqual(starts.map(c => value(c.args, '--prefill')), ['512', '512', '256', '128']);
  assert.equal(control.state().instances.length, 0);
  assert.equal(control.models().find(m => m.id === model.id).engineOptions.strata.vramReserve, 384);
});

test('Strata tuning trials never substitute parameters on a prompt-buffer failure', async t => {
  const { starts, outcome } = await setup(t, { persist: false });
  assert.equal(outcome.state, 'error'); assert.equal(starts.length, 1);
});

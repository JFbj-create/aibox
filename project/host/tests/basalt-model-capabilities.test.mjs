import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { parseBasaltKvFormats, compatibleBasaltKv, createBasaltModelCapabilities, basaltModelFlags } from '../server/basalt-model-capabilities.mjs';

test('native accepted KV lists retain the engine default and never include diagnostic words', () => {
  const formats = parseBasaltKvFormats('[server] error: pack: --kv nvfp4: invalid value; accepted: fp8 (default), int8 (requested --kv nvfp4)');
  assert.deepEqual(formats, { supported: ['fp8', 'int8'], default: 'fp8' });
  assert.equal(compatibleBasaltKv('nvfp4', formats), 'fp8');
  assert.equal(compatibleBasaltKv('int8', formats), 'int8');
  assert.equal(compatibleBasaltKv('fp16', formats), null);
  assert.equal(compatibleBasaltKv('typo', formats), null);
  assert.equal(parseBasaltKvFormats('unknown argument: --kv'), null);
});

test('selected-build model restrictions remove irrelevant fields without borrowing server declarations', () => {
  const table = '[engine]\nmodel.flag = {}\nprefill.flag = {models = ["qwen4exp"]}\nkv.flag = {models = ["qwen4exp", "mistral5"]}\n[server]\nprefill.flag = {}\n';
  assert.deepEqual(basaltModelFlags(table, 'mistral5', ['--model', '--prefill', '--kv']), ['--model', '--kv']);
  assert.deepEqual(basaltModelFlags(table, 'qwen4exp', ['--model', '--prefill', '--kv']), ['--model', '--prefill', '--kv']);
  assert.equal(basaltModelFlags('old table', 'mistral5', ['--kv']), null);
});

test('capabilities are cached by binary, model and selected flag-table revisions; no weights are loaded', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'aibox-capabilities-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  mkdirSync(join(dir, 'bin')); mkdirSync(join(dir, 'data'));
  const executable = join(dir, 'bin', 'basalt.exe'), path = join(dir, 'model.basalt'), table = join(dir, 'data', 'flags.toml');
  writeFileSync(executable, 'binary'); writeFileSync(path, 'model');
  writeFileSync(table, '[engine]\nmodel.flag = {}\ngpu-plan.flag = {}\nprefill.flag = {models = ["qwen4exp"]}\n');
  let calls = 0;
  const probe = createBasaltModelCapabilities(async (_exe, args) => {
    calls++;
    assert.ok(args.includes('--gpu-plan'));
    assert.ok(!args.includes('serve'));
    if (args.includes('__aibox_capability_probe__')) throw Object.assign(Error(), { code: 2, stderr: '--kv probe: invalid value; accepted: fp8 (default), int8' });
    assert.equal(args.at(-1), '--help');
    return { stdout: '--model --gpu-plan --prefill --kv' };
  });
  const input = { executable, model: { path, architecture: 'mistral5' } };
  const first = await probe(input);
  assert.ok(first.verified && first.flagsVerified);
  assert.ok(!first.flags.includes('--prefill'));
  first.kv.supported.length = 0;
  assert.equal((await probe(input)).kv.supported.length, 2);
  assert.equal(calls, 2);
  writeFileSync(table, '[engine]\nmodel.flag = {}\ngpu-plan.flag = {}\n');
  await probe(input); assert.equal(calls, 4);
  writeFileSync(path, 'replaced-model'); await probe(input); assert.equal(calls, 6);
  writeFileSync(executable, 'new-binary'); await probe(input); assert.equal(calls, 8);
});

test('aborted capability probes stop immediately and are not cached', async () => {
  const abort = new AbortController(); let calls = 0;
  const probe = createBasaltModelCapabilities(async () => { calls++; abort.abort(); throw abort.signal.reason; });
  await assert.rejects(probe({ executable: 'test', model: { path: 'pack' }, signal: abort.signal }), { name: 'AbortError' });
  assert.equal(calls, 1);
});

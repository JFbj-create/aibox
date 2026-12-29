import test from 'node:test';
import assert from 'node:assert/strict';
import { buildBasaltArgs } from '../server/basalt-control.mjs';
import { basaltKvFloor, basaltKvPlacement, isKvMemoryFailure, recoveryCandidates, smallerKvFloor, smallerPrefillAfterGpuFailure } from '../server/basalt-memory.mjs';
import { contextAwareStream, isContextOverflow } from '../server/agent/context-budget.mjs';
import { isContextFailure } from '../server/agent/events.mjs';

const failure = 'request exceeds the context window: prompt (11291 tokens) exceeds the context the KV pool has room for (elastic KV: 11427 cells of KV (+216 MiB) would take the expert cache below the 360 slots the next prompt chunk needs); requests are never truncated';
test('indexer VRAM allocation is preserved as a device-backing failure, without context compaction', async () => {
  for (const detail of ['elastic KV: not enough GPU backing for the KV indexer tables: 6 MiB required, 0 MiB available',
    'elastic KV: GPU indexer tables need 6 MiB; no safe device pages could be reclaimed']) {
    for (const throws of [true, false]) {
      async function* stream() {
        if (throws) throw new Error(detail);
        yield { type: 'finish', reason: { kind: 'error', failure: { message: detail } } };
      }
      const chunks = []; for await (const c of contextAwareStream(stream())) chunks.push(c);
      assert.equal(chunks[0].reason.failure.code, 'KV_DEVICE_BACKING_FAILED');
      assert.equal(chunks[0].reason.failure.detail, detail);
      assert.equal(isContextFailure(chunks[0].reason.failure), false);
    }
  }
});
test('active RAM KV is reported only by a capable running engine and preserves its real shared capacity', () => {
  const engine = { context: 1048576, kv_resident: 0, elastic_kv_ceiling: 524288, kv_host_mib: 256 };
  assert.deepEqual(basaltKvPlacement({ engine }, 1048576), { selected: 1048576, active: 524288, placement: 'elastic', limited: true });
  const live = { ...engine, kv_paging: 1, kv_placement: 'gpu-first-host', kv_gpu_mib: 1024 };
  assert.deepEqual(basaltKvPlacement({ engine: live }, 1048576), { selected: 1048576, active: 524288, placement: 'gpu-first-host', limited: true, gpuMiB: 1024, ramMiB: 256 });
  assert.equal(basaltKvPlacement({ engine: { ...live, kv_host_mib: -1 } }, 1048576).ramMiB, null);
  assert.equal(basaltKvPlacement({ engine: { ...live, kv_resident: 32768 } }, 1048576).placement, 'streaming');
  assert.equal(basaltKvPlacement({ engine: { ...live, kv_paging: 0 } }, 1048576).placement, 'elastic');
});
test('small-card fallback uses only a smaller explicit engine capacity and never guesses from generic OOM', () => {
  assert.equal(smallerKvFloor(new Error('--kv-pool 16384 needs 164 MiB of KV, 44 MiB available; limit is --kv-pool 3816'), 65536), 3712);
  assert.equal(smallerKvFloor('limit is --kv-pool 512', 65536), null);
  assert.equal(smallerKvFloor('limit is --kv-pool 32768', 65536), null);
  assert.equal(smallerKvFloor('CUDA out of memory', 65536), null);
});
test('GPU prompt-buffer failures halve only the prefill chunk and stop at 128', () => {
  const log = 'strata serve: prefill: device buffers for a chunk of 512 tokens do not fit (0 of 8123 MiB free); the GPU has too little free VRAM for the prompt path';
  assert.equal(smallerPrefillAfterGpuFailure(log, 512), 256);
  assert.equal(smallerPrefillAfterGpuFailure(log, 256), 128);
  assert.equal(smallerPrefillAfterGpuFailure(log, 128), null);
  assert.equal(smallerPrefillAfterGpuFailure('CUDA out of memory', 512), null);
});
test('elastic KV exhaustion does not trigger token-window compaction even when wrapped in a context error code', async () => {
  assert.equal(isKvMemoryFailure(new Error(failure)), true);
  assert.equal(isContextOverflow({ message: failure, code: 'context_length_exceeded' }), false);
  assert.equal(isContextFailure({ message: failure }), false);
  assert.equal(isContextOverflow(new Error('prompt (200000 tokens) exceeds the context window (131072)')), true);
  async function* stream() { throw new Error(failure); }
  const chunks = []; for await (const c of contextAwareStream(stream())) chunks.push(c);
  assert.equal(chunks[0].reason.failure.code, 'KV_MEMORY_EXHAUSTED');
  assert.equal(chunks[0].reason.failure.detail, failure);
  assert.equal(isContextFailure(chunks[0].reason.failure), false);
});
test('Basalt vision keeps scratch reserve and a bounded aggregate KV floor without lowering the selected context', () => {
  const model = { path: 'model.basalt', alias: 'model', max_context: 1048576, vision_default: true, vram_reserve_mib: 0 };
  const args = buildBasaltArgs(model, { context: 1048576, vision: 'yes' }, 18000);
  assert.ok(Number(args[args.indexOf('--vram-reserve-mib') + 1]) >= 256);
  assert.equal(args[args.indexOf('--kv-pool') + 1], '16384');
  assert.equal(args[args.indexOf('--max-context') + 1], '1048576');
  assert.equal(basaltKvFloor(8192), 8192);
  assert.ok(!buildBasaltArgs({ ...model, kv_resident: 24576 }, {}, 18000).includes('--kv-pool'));
});

test('KV backing faults preserve diagnostics instead of inventing a smaller memory budget', async () => {
  for (const detail of [
    "elastic KV: backing new KV pages failed: cannot initialize the array's new backing",
    "elastic KV: backing new KV pages failed: cannot initialize the array's new backing: invalid argument",
    'elastic KV: zeroing new KV pages failed: an illegal memory access was encountered',
  ]) {
    assert.equal(isKvMemoryFailure(detail), false);
    assert.equal(isContextOverflow({ message: detail, code: 'context_length_exceeded' }), false);
    for (const throws of [true, false]) {
      async function* stream() {
        if (throws) throw new Error(detail);
        yield { type: 'finish', reason: { kind: 'error', failure: { message: detail } } };
      }
      const chunks = []; for await (const c of contextAwareStream(stream())) chunks.push(c);
      assert.equal(chunks[0].reason.failure.code, 'KV_BACKING_FAILED');
      assert.equal(chunks[0].reason.failure.detail, detail);
      assert.match(chunks[0].reason.failure.message, /底层错误/);
      assert.equal(isContextFailure(chunks[0].reason.failure), false);
    }
  }
  assert.equal(isKvMemoryFailure("elastic KV: cannot initialize the array's new backing: out of memory"), true);
});

test('vision workspace exhaustion preserves the real cause without reporting a full conversation window', async () => {
  const detail = "the image could not be read: the image needs 1.53 GiB of expert-cache slots and the cache's 814 live slots hold 1.34 GiB";
  for (const throws of [true, false]) {
    async function* stream() {
      if (throws) throw new Error(detail);
      yield { type: 'finish', reason: { kind: 'error', failure: { code: 'invalid_request_error', message: detail } } };
    }
    const chunks = []; for await (const chunk of contextAwareStream(stream())) chunks.push(chunk);
    assert.equal(chunks[0].reason.failure.code, 'VISION_MEMORY_EXHAUSTED');
    assert.equal(chunks[0].reason.failure.detail, detail);
    assert.match(chunks[0].reason.failure.message, /图片编码器/);
    assert.equal(isContextOverflow(chunks[0].reason.failure), false);
  }
});
test('recovery keeps eight-bit KV, context, vision and parallelism while bounding prompt scratch space', () => {
  const base = { engine: 'basalt', context: 262144, vision: 'yes', parallel: 6, values: { kv: 'int8', prefill: 'auto', vram_reserve_mib: 0, checkpoint_pool_mib: 128 } };
  const choices = recoveryCandidates(base);
  assert.equal(choices.length, 2);
  for (const c of choices) { assert.equal(c.context, base.context); assert.equal(c.vision, base.vision); assert.equal(c.parallel, 6); assert.equal(c.values.kv, 'int8'); assert.ok(c.values.vram_reserve_mib >= 512); assert.ok(c.values.checkpoint_pool_mib >= 256); }
  assert.deepEqual(recoveryCandidates({ engine: 'ollama' }), []);
});

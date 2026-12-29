import assert from 'node:assert/strict';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { proxyCompletion } from '../server/inference.mjs';

async function load(file) {
  const result = await build({ entryPoints: [fileURLToPath(new URL('../src/lib/' + file, import.meta.url))], bundle: true, write: false, platform: 'node', format: 'esm' });
  return import(`data:text/javascript;base64,${Buffer.from(result.outputFiles[0].text).toString('base64')}`);
}
const { chatMetrics } = await load('chat-metrics.ts');
const { conversationRuntime } = await load('conversation-monitor.ts');
const chat = (id, working = true) => ({ id, title: id, messages: [{ role: 'assistant', streaming: working, inputTokens: 100, tokens: 10, contextUsed: 110 }] });
const engine = (id, slots, context = 32768) => ({ id, status: 'ready', context, metrics: { engine: { max_context: context }, live: { slot_details: slots } } });
const slot = (session_id, ctx_used, busy = true) => ({ id: session_id, session_id, ctx_used, is_processing: busy, state: busy ? 'generating' : 'idle' });

test('header context advances with its live slot even when saved turn usage has not changed', () => {
  const a = chat('a');
  for (const used of [158, 1000, 3915]) {
    const reading = conversationRuntime([engine('local', [slot('a', used)])], [a], a);
    const actual = chatMetrics(a, null, reading.instance.context, Date.now(), reading);
    assert.equal(actual.used, used); assert.equal(actual.pct, 100 * used / 32768);
  }
});

test('multi-chat readings follow their own engine rather than the default model or global monitor', () => {
  const a = chat('a'), b = chat('b');
  const instances = [engine('default', [slot('b', 20000)], 262144), engine('selected', [slot('a', 4500)], 8192)];
  const reading = conversationRuntime(instances, [a,b], a);
  assert.equal(reading.instance.id, 'selected'); assert.equal(reading.usedTokens, 4500);
  const monitor = { phase: 'generating', context: { sessionId: 'b', usedTokens: 20000, maxTokens: 262144 }, outputTps: 999, promptTps: 888 };
  assert.equal(chatMetrics(a, monitor, 8192).used, 110);
  assert.notEqual(chatMetrics(a, monitor, 8192).speed, 999);
});

test('anonymous slots are associated only with one unambiguous active conversation and engine', () => {
  const a = chat('a'), b = chat('b'), anonymous = { id: 0, ctx_used: 1200, is_processing: true };
  assert.equal(conversationRuntime([engine('one', [anonymous])], [a], a).usedTokens, 1200);
  assert.equal(conversationRuntime([engine('one', [anonymous])], [a,b], a), null);
  assert.equal(conversationRuntime([engine('one', [anonymous]), engine('two', [anonymous])], [a], a), null);
  assert.equal(conversationRuntime([engine('one', [slot('warmup', 999)])], [a], a), null);
});

test('cache resets and compaction may lower usage; idle cached replicas cannot undo final usage', () => {
  const a = chat('a');
  assert.equal(chatMetrics(a, null, 32768, Date.now(), { usedTokens: 0, processing: true }).used, 0);
  assert.equal(chatMetrics(a, null, 32768, Date.now(), { usedTokens: NaN, processing: true }).used, 110);
  assert.equal(chatMetrics(chat('a', false), null, 32768, Date.now(), { usedTokens: 9000, processing: false }).used, 110);
  const cached = conversationRuntime([engine('local', [slot('a', 9000, false)])], [a], a);
  assert.equal(cached.processing, false);
  assert.equal(chatMetrics(a, null, 32768, Date.now(), cached).used, 110, 'waiting for a request must not revive an idle cached replica');
  const measuredOnly = { ...a, messages: [{ role: 'assistant', streaming: false, contextUsed: 307 }] };
  assert.equal(chatMetrics(measuredOnly, null, 32768).used, 307, 'a context measurement survives without aggregate billing counters');
  const remote = { ...a, messages: [{ ...a.messages[0], remoteModel: true }] };
  assert.equal(chatMetrics(remote, null, 32768, Date.now(), { usedTokens: 9999, processing: true }).used, 110);
});

test('engines without slot telemetry publish streamed usage even without throughput timings', async t => {
  const original = globalThis.fetch;
  t.after(() => { globalThis.fetch = original; });
  globalThis.fetch = async () => new Response([
    { choices: [{ delta: { content: 'hello' } }], usage: { prompt_tokens: 300, completion_tokens: 1 } },
    { choices: [{ delta: { content: ' world' }, finish_reason: 'stop' }], usage: { prompt_tokens: 300, completion_tokens: 7 } },
  ].map(packet => `data: ${JSON.stringify(packet)}\n\n`).join('') + 'data: [DONE]\n\n', { headers: { 'content-type': 'text/event-stream' } });
  const frames = [];
  const result = await proxyCompletion({ baseUrl: 'http://fixture/v1', message: 'hi', onFrame: frame => frames.push(frame) });
  assert.deepEqual(frames.filter(frame => frame.type === 'stats' && frame.contextTokens !== undefined).map(frame => frame.contextTokens), [301, 307]);
  assert.equal(frames.at(-1).contextTokens, 307); assert.equal(result.contextTokens, 307);
});

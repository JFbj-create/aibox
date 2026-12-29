import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { proxyCompletion } from '../server/inference.mjs';
import { admitLocal, contextLimits } from '../server/context-pressure.mjs';
import { completionTelemetry } from '../server/basalt-engine-telemetry.mjs';

const full = 'request exceeds the context window: prompt (300123 tokens) exceeds the context the KV pool has room for (elastic KV: would take the expert cache below the 300 slots)';
const history = [
  { role: 'user', content: '目标' + 'a'.repeat(460000) },
  { role: 'assistant', content: '第一步' + 'b'.repeat(450000) },
  { role: 'user', content: '上一条' }, { role: 'assistant', content: '上次回答' },
];
function fixture(t, respond) {
  const frames = [], calls = [], original = globalThis.fetch;
  t.after(() => { globalThis.fetch = original; });
  globalThis.fetch = async (url, req) => {
    const body = JSON.parse(req.body);
    calls.push(body);
    const out = respond?.(body, calls.length);
    if (out) return out;
    const content = body.session_id.startsWith('summary-') ? '早期目标与进度摘要' : '本次回答';
    return sse({ choices: [{ delta: { content } }], usage: { prompt_tokens: 300, completion_tokens: 8 } });
  };
  const options = { instance: { id: t.name, context: 1048576, parallel: 2 },
    baseUrl: 'http://fixture/v1', modelId: 'local', sessionId: 's', systemPrompt: '系统规则',
    message: '本次提问', history, onFrame: frame => frames.push(frame) };
  return { calls, frames, options, run: patch => proxyCompletion({ ...options, ...patch }) };
}
const sse = (...rows) => new Response(rows.map(r => 'data: ' + JSON.stringify(r) + '\n\n').join(''));

test('1M plain chat folds a 300K KV refusal, retains latest image and reuses the summary until an edit', async t => {
  const { run, calls, frames } = fixture(t, (_, i) => i === 1 ? new Response(full, { status: 400 }) : null);
  await run({ images: [{ url: 'data:image/png;base64,AA==' }], extra: { strata_mcp: true } });
  const main = calls.filter(c => c.session_id === 's');
  assert.equal(main.length, 2);
  assert.ok(calls.length > 2);
  assert.ok(calls.slice(1, -1).every(c => !c.strata_mcp && c.max_tokens));
  assert.deepEqual(main[0].messages.at(-1), main[1].messages.at(-1));
  assert.deepEqual(main[1].messages[0], { role: 'system', content: '系统规则' });
  assert.deepEqual(main[1].messages.slice(-3, -1), history.slice(-2));
  assert.equal(frames.filter(f => f.type === 'done').length, 1);
  assert.deepEqual(frames.filter(f => f.type === 'delta').map(f => f.text), ['本次回答']);
  const n = calls.length;
  await run();
  assert.equal(calls.length, n + 1);
  assert.ok(calls.at(-1).messages.some(m => m.content === '早期目标与进度摘要'));
  await run({ history: [{ role: 'user', content: '已编辑' }, ...history.slice(1)] });
  assert.ok(!calls.at(-1).messages.some(m => m.content === '早期目标与进度摘要'));
});

test('active capacity starts compaction proactively and a streaming refusal cannot replay visible text', async t => {
  const { run, calls, options } = fixture(t);
  options.instance.contextCapacity = { active: 240000 };
  await run();
  assert.match(calls[0].session_id, /^summary-/);
  assert.equal(calls.at(-1).session_id, 's');
  let count = 0;
  globalThis.fetch = async () => {
    count++;
    return sse({ choices: [{ delta: { content: '已输出' } }] }, { error: { message: full } });
  };
  await assert.rejects(run({ sessionId: 'other', history: history.slice(-2) }), /elastic KV/);
  assert.equal(count, 1);
});

test('abort during summary prevents replay; hardware errors do not cause compaction', async t => {
  const abort = new AbortController();
  const { run, calls } = fixture(t, (_, i) => {
    if (i === 1) return new Response('elastic KV: GPU indexer tables need 6 MiB', { status: 400 });
    if (i === 2) return sse({ error: { message: full } });
    abort.abort();
    throw abort.signal.reason;
  });
  await assert.rejects(run(), /indexer tables/);
  assert.equal(calls.length, 1);
  await assert.rejects(run({ signal: abort.signal }), { name: 'AbortError' });
  assert.equal(calls.length, 3);
});

test('shared capacity admits parallel small turns, queues large turns and releases cancelled waiters', async () => {
  const instance = { id: 'queue', context: 1048576, parallel: 3, contextCapacity: { active: 300000 } };
  assert.equal(contextLimits({ ...instance, contextCapacity: { active: 2097152 } }).usable, 1048576);
  const first = await admitLocal(instance, 190000);
  const second = await admitLocal(instance, 30000);
  const controller = new AbortController();
  const waiting = admitLocal(instance, 190000, controller.signal);
  controller.abort();
  await assert.rejects(waiting, { name: 'AbortError' });
  let queued = false;
  const pending = admitLocal(instance, 220000, undefined, () => { queued = true; });
  assert.equal(queued, true);
  first();
  const last = await pending;
  last(); second();
});

test('cached prompt contributes to occupancy but not prefill speed', () => {
  const m = completionTelemetry({ prompt_progress: { processed: 1800, cache: 1600, total: 2000, time_ms: 100 } });
  assert.equal(m.tokensIn, 2000); assert.equal(m.promptTps, 2000);
  const end = completionTelemetry({ timings: { prompt_n: 400, cache_n: 1600, prompt_ms: 200 } });
  assert.equal(end.tokensIn, 2000); assert.equal(end.promptTps, 2000);
});

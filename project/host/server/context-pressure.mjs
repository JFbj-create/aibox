// The slot limit, the shared active KV budget and a refusal on this session
// are three different things. None of them changes the saved context setting.
export function contextLimits(instance = {}) {
  const engine = instance.metrics?.engine;
  const slot = [instance.context, engine?.max_context].filter(n => Number.isSafeInteger(n) && n > 0);
  const window = slot.length ? Math.min(...slot) : 0;
  const active = instance.contextCapacity?.active ?? instance.activeKv;
  const shared = Number.isSafeInteger(active) && active > 0 ? active : 0;
  return { window, shared, usable: shared && window ? Math.min(window, shared) : window || shared };
}

// A refusal to grow a long KV allocation can be resolved by shortening the
// *history*. A broken mapping, a vision encoder or another running request cannot.
export function kvPressure(failure, estimated = 0) {
  const e = failure?.error ?? failure;
  const text = [typeof e === 'string' ? e : e?.message, e?.detail, e?.details, e?.cause?.message].filter(Boolean).join(' ');
  // Distinguish a long prompt refused at admission from an unrelated
  // allocation failure. In particular, never infer a limit from free MiB.
  const admission = /context the KV pool has room for|context_kv_room/i.test(text);
  if (/indexer tables/i.test(text) && !admission) return 0;
  if (/image (?:needs|could not|encoder)|vision encoder|illegal memory|invalid argument|backing is uncertain|mapping could not be restored|(?:initialize|zeroing).*backing/i.test(text)) return 0;
  if (/KV pool had no room|every running request waited/i.test(text)) return estimated >= 65536 ? estimated : 0;
  if (!admission && !(e?.code === 'KV_MEMORY_EXHAUSTED' || /elastic KV:|context the KV pool has room for|KV (?:pool|cache).{0,60}(?:too small|exhausted|no space|not enough room)|KV 与专家缓存超过/i.test(text))) return 0;
  const tokens = Number(/(?:prompt|request)\s*\(?([\d,]+)\s+tokens/i.exec(text)?.[1]?.replaceAll(',', ''))
    || Number(/([\d,]+) cells of KV/i.exec(text)?.[1]?.replaceAll(',', '')) || estimated;
  return tokens >= 16384 ? tokens : 0;
}

export function refusedWindow(text, fallback) {
  const n = Number(/(?:available context size|in the context|maximum context length(?: is)?|context window(?: of)?)\s*[:(]?\s*([\d,]+)/i.exec(text)?.[1]?.replaceAll(',', ''));
  return n >= 512 ? Math.min(n, fallback || n) : fallback;
}

// Estimate only the text on the wire. Never charge a base64 string as text.
export function textPrice(text) {
  if (!text?.length) return 0;
  const bytes = Buffer.byteLength(text);
  return Math.ceil(bytes / 3.5 + (bytes - text.length) * .09);
}
export function promptPrice(messages) {
  let tokens = 0;
  for (const m of messages ?? []) {
    tokens += 8;
    if (typeof m.content === 'string') tokens += textPrice(m.content);
    else if (Array.isArray(m.content)) for (const part of m.content)
      tokens += part?.type === 'image_url' ? 1024 : textPrice(part?.text);
    for (const call of m.tool_calls ?? []) tokens += textPrice(call.function?.arguments);
  }
  return tokens;
}

// FIFO admission for local inference only. Concurrent short chats still run
// together. Never reject a single request based on a predicted token count.
const queues = new Map();
export function admitLocal(instance, tokens, signal, queued) {
  signal?.throwIfAborted();
  if (!instance?.id) return Promise.resolve(() => {});
  const id = instance.id;
  const state = queues.get(id) ?? { active: 0, reserved: 0, waiting: [] };
  queues.set(id, state);
  function pump() {
    while (state.waiting.length) {
      const item = state.waiting[0];
      const { shared } = contextLimits(item.instance);
      const live = item.instance.metrics?.live?.slots;
      const reported = Array.isArray(live) ? live.length : live?.total;
      const slots = Math.max(1, Math.min(6, Number(item.instance.parallel) || 6, Number(reported) || 6));
      if (state.active && (state.active >= slots || shared && state.reserved + item.cost > shared)) break;
      state.waiting.shift();
      item.signal?.removeEventListener('abort', item.cancel);
      state.active++;
      state.reserved += item.cost;
      let done = false;
      item.resolve(() => {
        if (done) return;
        done = true;
        state.active--;
        state.reserved -= item.cost;
        pump();
      });
    }
    if (!state.active && !state.waiting.length) queues.delete(id);
  }
  return new Promise((resolve, reject) => {
    const room = Math.min(4096, Math.ceil((contextLimits(instance).window || 32768) / 8));
    const item = { instance, cost: tokens + room, signal, resolve, cancel() {
      const at = state.waiting.indexOf(item);
      if (at < 0) return;
      state.waiting.splice(at, 1);
      reject(signal.reason);
      pump();
    } };
    state.waiting.push(item);
    pump();
    if (state.waiting.includes(item)) {
      signal?.addEventListener('abort', item.cancel, { once: true });
      queued?.();
    }
  });
}

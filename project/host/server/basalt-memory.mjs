import { isBasaltFamily } from './basalt-engine-catalog.mjs';
/** Resource exhaustion is distinct from a conversation exceeding its token limit. */
export function isKvMemoryFailure(error) {
  const text = [typeof error === 'string' ? error : error?.message, error?.cause?.message, error?.failure?.message, error?.error?.message].filter(Boolean).join(' ');
  if (/backing new KV pages failed|cannot initialize the array|zeroing new KV pages failed|backing is uncertain|KV mapping could not be restored/i.test(text) &&
      !/out of memory|memory allocation|not enough|reserve .*stays free/i.test(text)) return false;
  return /elastic KV:|context the KV pool has room for|KV pool had no room|--kv-pool\s+\d+\s+needs\s+\d+\s+MiB|limit is --kv-pool\s+\d+|expert.cache.*(?:below|slots|room)|VRAM.*(?:pool may use|window graphs)|(?:CUDA|GPU).*out of memory/i.test(text);
}

/** An advertised context ceiling is not proof that the active KV can reach it. */
export function basaltKvCapacity(metrics) {
  const engine = metrics?.engine ?? {};
  const context = Number(engine.max_context ?? engine.context);
  if (Number(engine.kv_resident) > 0) return Number.isFinite(context) && context > 0 ? context : null;
  const direct = metrics?.context?.elastic_kv_ceiling ?? engine.elastic_kv_ceiling ?? metrics?.kv?.capacity_tokens ?? metrics?.live?.kv?.capacity_tokens;
  if (typeof direct === 'number' && Number.isFinite(direct) && direct >= 0) return direct;
  const cards = [...String(engine.kv_room ?? '').matchAll(/cuda\d+:\d+:(\d+)/g)].map(match => Number(match[1]));
  return cards.length ? Math.min(...cards) : null;
}

/** Only advertise active paging when the running native engine reports it, never from a selected context. */
export function basaltKvPlacement(metrics, selected) {
  const engine = metrics?.engine ?? {}, active = basaltKvCapacity(metrics);
  const streaming = Number(engine.kv_resident) > 0;
  const paging = !streaming && Number(engine.kv_paging) === 1 && engine.kv_placement === 'gpu-first-host';
  const mib = value => typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : null;
  return { selected, active, placement: streaming ? 'streaming' : paging ? 'gpu-first-host' : 'elastic',
    limited: active !== null && active < selected,
    ...(paging ? { gpuMiB: mib(engine.kv_gpu_mib), ramMiB: mib(engine.kv_host_mib) } : {}) };
}

// A prompt must have backing before auto-sized expert weights consume the card.
// This is an aggregate floor, not the user's context limit or a per-chat cap.
export function basaltKvFloor(context, configured = 16384) {
  return Math.max(0, Math.min(Number(context) || 131072, Number(configured) || 0));
}

/** Only accept the engine's explicit KV-floor capacity; never guess from an OOM. */
export function smallerKvFloor(error, context, current = 16384) {
  const text = typeof error === 'string' ? error : error?.message ?? '';
  const match = /limit is --kv-pool\s+(\d+)/i.exec(text);
  if (!match) return null;
  const capacity = Math.floor(Number(match[1]) / 128) * 128;
  return capacity >= 1024 && capacity < basaltKvFloor(context, current) ? capacity : null;
}

/** Reduce only the failed prompt chunk when Strata reports a concrete GPU prefill allocation OOM. */
export function smallerPrefillAfterGpuFailure(error, current = 'auto') {
  const text = typeof error === 'string' ? error : error?.message ?? '';
  if (!/prefill:\s*device buffers for a chunk of\s+\d+\s+tokens do not fit/i.test(text)
      || !/GPU has too little free VRAM for the prompt path/i.test(text)) return null;
  const match = /prefill:\s*device buffers for a chunk of\s+(\d+)\s+tokens do not fit/i.exec(text);
  const failedChunk = Number(match?.[1]);
  const requested = Number(current);
  const from = Number.isInteger(requested) && requested >= 128 ? Math.min(requested, failedChunk) : failedChunk;
  const next = Math.max(128, Math.floor(from / 2 / 128) * 128);
  return next < from ? next : null;
}

/** Strata's separate launcher uses camelCase options, not Basalt's values bag. */
export function strataPromptMemoryRecovery(error, options = {}, attempt = 0) {
  if (!Number.isInteger(attempt) || attempt < 0 || attempt >= 3) return null;
  const text = typeof error === 'string' ? error : error?.message ?? '';
  const match = /prefill:\s*device buffers for a chunk of\s+(\d+)\s+tokens do not fit\s*\((\d+) of (\d+) MiB free at the failure;\s*(\d+) MiB taken, the failing buffer wanted\s*(\d+) MiB\)/i.exec(text);
  if (!match || !/GPU has too little free VRAM for the prompt path/i.test(text)) return null;
  const [, chunk, , total, taken, wanted] = match.map(Number);
  if (!(chunk >= 128 && total > 0 && wanted > 0 && taken + wanted < total)) return null;
  const currentReserve = Math.max(0, Number(options.vramReserve) || 0);
  // The cache is sized before prompt buffers. Price the *measured* allocations
  // first, instead of repeatedly shrinking chunks behind the same full cache.
  const vramReserve = Math.max(currentReserve, Math.ceil((taken + wanted + 256) / 256) * 256);
  if (attempt === 0 && vramReserve > currentReserve) return { vramReserve };
  const prefill = smallerPrefillAfterGpuFailure(text, options.prefill ?? chunk);
  return prefill === null ? null : { vramReserve, prefill };
}

export function recoveryCandidates(candidate, model = {}) {
  if (!isBasaltFamily(candidate.engine)) return [];
  const values = candidate.values ?? {};
  const reserve = Math.max(512, Number(values.vram_reserve_mib) || 0);
  const candidates = [256, 128].map((prefill, index) => ({
    ...candidate, label: `${candidate.label}（KV 空间恢复 ${index + 1}）`,
    values: { ...values, prefill, vram_reserve_mib: reserve, kv_pool: basaltKvFloor(candidate.context),
      checkpoint_pool_mib: Math.max(256, Number(values.checkpoint_pool_mib) || 256) },
  }));
  if (model.architecture === 'qwen4exp' && values.drafting !== 'off' && Number(values.spec ?? 8) >= 2) {
    candidates.push({ ...candidate, label: `${candidate.label}（释放草稿层显存）`,
      values: { ...values, spec: 0, prefill: values.prefill ?? 'auto',
        ram_reserve_mib: Math.max(2048, Number(values.ram_reserve_mib) || 0),
        checkpoint_pool_mib: Math.max(512, Number(values.checkpoint_pool_mib) || 0) } });
  }
  // Smaller prompt chunks cannot fix an active KV that has nowhere to grow.
  // Only exercise the architecture's supported host-backed path as an explicit
  // benchmark candidate; never change the user's live placement or precision.
  if (model.architecture === 'qwen4exp' && candidate.context > 20480 && !Number(values.kv_resident)
      && ['int8', 'fp16'].includes(values.kv)) {
    candidates.push({ ...candidate, label: `${candidate.label}（GPU 与内存 KV 容量恢复）`,
      values: { ...values, kv_resident: 20480, spec: 0, drafting: 'off', prefill: 'auto',
        ram_reserve_mib: Math.max(2048, Number(values.ram_reserve_mib) || 0),
        checkpoint_pool_mib: Math.max(512, Number(values.checkpoint_pool_mib) || 0),
      } });
  }
  return candidates;
}

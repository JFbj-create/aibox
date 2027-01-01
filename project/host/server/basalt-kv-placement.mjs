/** Prefer native GPU placement. Validate both tiers before committing host memory. */
import { setTimeout as delay } from 'node:timers/promises';
import { smallerKvFloor } from './basalt-memory.mjs';
const MiB = 1024 ** 2, GiB = 1024 ** 3;
const count = value => typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : null;

/** Describe an estimate that the engine may still satisfy with elastic or hybrid placement. */
export function nativeMemoryFailure(memory) {
  if (memory?.verdict !== 'no') return null;
  const cards = memory.cards ?? [];
  const giB = bytes => `${(bytes / GiB).toFixed(2)} GiB`;
  const overTotal = cards.find(card => count(card.total) !== null && card.total > 0 && card.weights > card.total);
  const constrained = overTotal ?? cards.find(card => card.weights + card.reserve + card.workspace + card.runtime + card.vision + card.kv.full > card.free);
  let message = '当前引擎判定此模型的内存或显存预算不足，已在加载权重前停止。';
  if (constrained) {
    const card = constrained;
    const total = count(card.total) !== null && card.total > 0 ? `总显存 ${giB(card.total)}，` : '';
    message = `模型显存预算不足：GPU ${card.visible ?? card.device ?? 0} ${total}当前可用 ${giB(card.free)}；本次加载需要显存驻留权重 ${giB(card.weights)}、上下文缓存 ${giB(card.kv.full)}、运行缓冲与预留 ${giB(card.workspace + card.runtime + card.vision + card.reserve)}。`;
    if (overTotal) {
      message += '权重本身已超过该显卡总容量，仅降低上下文或把 KV 放入内存也无法解决。请使用容量足够的显卡或兼容多卡方案，或改用更小的兼容模型。';
    } else {
      message += '请释放其他 GPU 任务占用，或调整加载参数；不会自动降低所选上下文和缓存精度。';
    }
  }
  if (!constrained && memory.why) message += ` 引擎诊断：${memory.why}`;
  // Preserve the engine's explicit floor limit for the existing bounded recovery.
  if (constrained && /limit is --kv-pool\s+\d+/i.test(memory.why ?? '')) message += ` 引擎诊断：${memory.why}`;
  return Object.assign(new Error(message), { code: 'BASALT_MEMORY_INSUFFICIENT', nativeReason: memory.why || '',
    memoryPlan: memory, weightsExceedTotal: !!overTotal });
}

export function nativeMemoryPlan(stdout, { context, kv }) {
  let data;
  try { data = JSON.parse(String(stdout).trim()); } catch { return null; }
  const memory = data?.memory;
  if (data?.error && memory?.verdict !== 'no' || !memory || Number(memory.context) !== Number(context) || memory.kv !== kv
      || !Array.isArray(memory.cards) || !memory.cards.length) return null;
  if (memory.cards.some(card => ['free', 'reserve', 'weights', 'workspace', 'runtime', 'vision'].some(k => count(card[k]) === null)
      || count(card.kv?.full) === null)) return null;
  return memory;
}

export function needsHostKv(memory) {
  return memory.cards.filter(card => card.role !== 'peer').some(card =>
    card.kv.full + card.reserve + card.weights + card.workspace + card.runtime + card.vision > card.free
      || memory.experts?.total > 0 && card.experts?.full === 0);
}

export function hostExpertBudget(memory, requestedGiB = 14) {
  const host = memory.host;
  if (!host || ['available', 'pinned', 'ple', 'pageable'].some(k => count(host[k] ?? (k === 'pageable' ? 0 : undefined)) === null)) return null;
  // available is the native planner's RAM after the system reserve. Keep allocation/transfer headroom as well.
  const free = host.available - host.pinned - host.ple - (host.pageable ?? 0) - 512 * MiB;
  const budget = Math.floor(Math.min(Math.max(.25, Number(requestedGiB) || 14), free / GiB) * 4) / 4;
  return budget >= .25 ? budget : null; // zero means unbounded auto to the native engine
}

export async function planBasaltKvPlacement({ model, options, executable, port, runCommand, buildArgs, signal }) {
  const values = { ...(model.autotune?.[options.engine ?? model.engine ?? 'basalt']?.values ?? {}), ...(options.values ?? {}) };
  const context = Number(options.context ?? model.max_context ?? 131072), kv = options.values?.kv ?? options.kv ?? values.kv ?? model.kv ?? 'nvfp4';
  const gpu = String(model.gpu ?? '0');
  const qwenPlacement = model.architecture === 'qwen4exp';
  const unchanged = reason => ({ mode: qwenPlacement ? 'elastic' : 'native', reason });
  // Only native QSA exposes this residency contract. Never persist a hardware decision.
  const adaptive = qwenPlacement && options.engine === 'basalt' && context >= 262144
    && !options.kvPlacementMode;
  // Explicit placement and benchmark candidates must retain the settings the user selected.
  if ((!adaptive && options.persist === false) || Number(values.kv_resident ?? model.kv_resident) > 0
      || !['nvfp4', 'int8', 'fp16', 'fp8'].includes(kv) || !/^\d+$/.test(gpu)
      || /--(?:kv-resident|kv-disk|kv-pool|vram-elastic|gpu-mode|mmap-experts)\b/.test(model.extra_args ?? '')) return null;
  let launchValues = {}, floorRepaired = false, confirmedFailure = null;
  const notes = [];
  const answer = value => ({ ...value, ...(Object.keys(launchValues).length ? { launchValues: { ...launchValues } } : {}), ...(notes.length ? { notes: [...notes] } : {}) });
  const query = async placement => {
    signal?.throwIfAborted();
    const args = buildArgs(model, { ...options, values: { ...options.values, ...launchValues }, ...(placement ? { kvPlacement: placement } : {}) }, port);
    let result;
    try {
      result = await runCommand(executable, [...args, '--gpu-plan'], { windowsHide: true, timeout: 30000, maxBuffer: 2 * MiB, signal });
    } catch (error) {
      signal?.throwIfAborted();
      // Some engine versions return nonzero while still providing a complete
      // estimate. Keep it for diagnostics and bounded KV-floor recovery.
      if (typeof error?.code !== 'number' || !error.stdout) throw error;
      result = error;
    }
    const plan = nativeMemoryPlan(result.stdout, { context, kv });
    if (plan) return plan;
    let data; try { data = JSON.parse(String(result.stdout).trim()); } catch { /* Older builds may not expose planning JSON. */ }
    if (typeof data?.error === 'string' && data.error.trim()) {
      throw Object.assign(new Error(`引擎加载前检查失败：${data.error.slice(0, 1200)}`), { code: 'BASALT_PREFLIGHT_FAILED' });
    }
    if (typeof result.code === 'number') throw result;
    return null;
  };
  try {
    let baseline = await query(null);
    if (!baseline) return unchanged('原生引擎未提供完整的内存规划，保留当前缓存方案。');
    // Some architectures accept --kv-pool but have no fixed-floor contract.
    // Old shared defaults/tunings can carry a Qwen floor into these models.
    // Follow the actual native diagnostic, never change the context/precision.
    if (options.persist !== false && /--kv-pool[^\r\n]*(?:no floor|not supported)/i.test(baseline.why ?? '')) {
      launchValues.kv_pool = 0;
      floorRepaired = true;
      const checked = await query(null);
      if (checked) baseline = checked;
      notes.push('当前模型不支持固定 KV 启动保底，已改用引擎原生动态池；上下文与缓存精度保持不变。');
    }
    let failure = nativeMemoryFailure(baseline);
    confirmedFailure = failure;
    // Only the engine's explicit KV-floor capacity is actionable. This changes
    // the startup reservation, never the context ceiling, precision or batch.
    const floor = smallerKvFloor(baseline.why ?? '', context, values.kv_pool ?? model.kv_pool ?? 16384);
    if (failure && !failure.weightsExceedTotal && floor !== null && !options.kvFloorRetried) {
      launchValues.kv_pool = floor; floorRepaired = true;
      const checked = await query(null);
      if (checked) {
        baseline = checked; failure = nativeMemoryFailure(checked);
        confirmedFailure = failure;
      }
      notes.push(`加载前已按引擎容量将共享 KV 启动保底调整为 ${floor} 词元；上下文、缓存精度和预填充批量保持不变。`);
    }
    // A terminated GPU process can release allocations slightly later than its
    // process handle. Wait only after this loader actually stopped an instance,
    // only if the required working set fits physical capacity, and at most 3s.
    if (failure && !failure.weightsExceedTotal && options.gpuReleasePending && !floorRepaired) {
      const transient = plan => plan.cards.some(card => count(card.total) !== null && card.total > card.free
        && card.weights + card.reserve + card.workspace + card.runtime + card.vision + (card.kv.bytes ?? card.kv.full) <= card.total);
      for (const milliseconds of [250, 750, 1500]) {
        if (!transient(baseline)) break;
        await delay(milliseconds, undefined, { signal });
        const checked = await query(null); if (!checked) break;
        baseline = checked; failure = nativeMemoryFailure(checked);
        confirmedFailure = failure;
        if (!failure) { notes.push('已等待上一模型释放显存，加载前复查通过。'); break; }
        if (failure.weightsExceedTotal) break;
      }
    }
    if (failure && floorRepaired) failure.kvFloorRetried = true;
    if (failure) notes.push('引擎的显存规划按完整上下文估算为紧张；仍将按所选上下文、缓存精度和视觉设置启动，由引擎实际分配并判断能否运行。');
    if (!qwenPlacement) return answer(unchanged(failure ? '显存规划仅作提示，继续尝试引擎原生的弹性与混合缓存。' : '已检查模型的内存与显存规划，使用此架构的原生缓存方案。'));
    if (!needsHostKv(baseline)) return answer(unchanged('所选上下文可驻留显存；空闲对话按压力迁移到内存。'));
    // Require the engine's own per-precision capacity, not a launcher estimate.
    // A working set which fits at startup may still run out of expert slots later.
    const capacity = baseline.largest_context?.[kv];
    const longRecovery = adaptive && count(capacity?.fits) !== null && capacity.fits < context
      && count(baseline.host?.available) !== null && baseline.experts?.total > 0;
    if (!longRecovery && options.kvPlacementMode !== 'streaming') return answer(unchanged('使用引擎原生缓存调度；活跃 KV 容量按实际指标报告，分层方案仅在明确选择或调优验证后启用。'));
    // The automatic drafter may select DFlash2 whose late head allocation
    // can starve graph capture after planning. Prefer a compact native MTP
    // head only under pressure, never rewrite an explicit drafting mode.
    const useMtp = longRecovery && (values.drafting ?? values.q4_mtp ?? model.drafter ?? 'auto') === 'auto'
      && model.drafting_default !== false && Number(values.spec ?? model.spec ?? 8) >= 2
      && model.draftModes?.includes('mtp') && model.draftModes?.includes('dflash2')
      && !/--(?:drafter|spec)\b/.test(model.extra_args ?? '');
    // Dynamic native paging leaves the full cache available to the prompt path.
    // A static full-window plan does not price its reclaimable host pages.
    if (longRecovery && options.nativePaging) return answer({
      mode: 'elastic', verifyPaging: true, ...(useMtp ? { autoDrafter: 'mtp' } : {}),
      reason: '优先显存，按实际对话长度分配，内存只承接溢出页。'
    });
    const requested = Math.max(1, Math.min(6, Number(options.parallel ?? model.max_running) || 1));
    // This planner already adds 2 GiB of post-plan RAM plus its file cache.
    // Don't reserve that 2 GiB twice, displacing hot experts onto disk.
    const ramReserveMiB = Math.max(longRecovery ? 512 : 2560, Number(values.ram_reserve_mib ?? model.ram_reserve_mib) || 0);
    const requestedBudget = values.resident_budget_gib ?? model.resident_budget_gib ?? 14;
    for (let activeSlots = requested; activeSlots >= 1; activeSlots--) {
      // Under severe pressure probe the balanced window first. A larger one
      // only increases device use; a smaller one can still rescue the slot.
      const windows = longRecovery && capacity.starts < context / 2 ? [32768, 20480] : [65536, 32768, 20480];
      for (const resident of windows.filter(n => n < context)) {
        const placement = { mode: 'streaming', ...(useMtp ? { autoDrafter: 'mtp' } : {}), resident, activeSlots, ramReserveMiB, residentBudgetGiB: .25 };
        let memory;
        try { memory = await query(placement); }
        catch (error) {
          if (!longRecovery || signal?.aborted || error?.code !== 'BASALT_PREFLIGHT_FAILED') throw error;
          continue;
        }
        if (!memory || !['fits', 'ram'].includes(memory.verdict)) continue;
        const budget = hostExpertBudget(memory, requestedBudget);
        if (budget === null) continue;
        // The expert budget affects host mappings and GPU bookkeeping too. Check
        // the actual budget being launched, not just the small discovery budget.
        const selected = { ...placement, residentBudgetGiB: budget };
        let checked;
        try { checked = await query(selected); }
        catch (error) {
          if (!longRecovery || signal?.aborted || error?.code !== 'BASALT_PREFLIGHT_FAILED') throw error;
          continue;
        }
        if (!checked || !['fits', 'ram'].includes(checked.verdict)) continue;
        if (longRecovery && (!(checked.host?.pinned > 0) || !(checked.largest_context?.[kv]?.starts >= context))) continue;
        const checkedBudget = hostExpertBudget(checked, budget);
        if (checkedBudget === null || checkedBudget < budget) continue;
        return answer({ ...selected, requestedSlots: requested, ...(longRecovery ? { longRecovery: true } : {}),
          hostKvMiB: Math.ceil(checked.host.pinned / MiB),
          reason: `KV 使用 GPU 与内存分层；${activeSlots} 个计算槽位，额外请求自动排队。` });
      }
    }
    return answer(unchanged(failure
      ? '显存估算不足以确认流式放置；继续尝试引擎原生的弹性显存 KV 与内存回退。'
      : '当前内存不足以安全启用活跃 KV 流式缓存；保留弹性显存与空闲缓存迁移。'));
  } catch (error) {
    if (signal?.aborted || error?.code === 'BASALT_PREFLIGHT_FAILED') throw error;
    if (floorRepaired) notes.push('共享 KV 启动保底已按引擎建议调整；复查暂不可用，继续由实际加载验证。');
    return answer(unchanged(confirmedFailure
      ? '显存规划后续检查暂不可用；仍交由引擎尝试原生弹性与混合缓存。'
      : '内存规划暂不可用，保留当前缓存方案。'));
  }
}

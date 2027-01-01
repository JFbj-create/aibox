/** Validate generated launch options against the selected binary AND model, without loading weights. */
import { statSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { createBasaltModelCapabilities, compatibleBasaltKv, parseBasaltKvFormats } from './basalt-model-capabilities.mjs';

// These are performance defaults shared by the client, not requirements of every
// architecture. Never silently drop context, KV precision, GPU or concurrency.
const optional = new Set([
  '--prefill', '--spec', '--drafter', '--ple-row-cache', '--adapt-every',
  '--prefill-cpu-share', '--pool-workers', '--pool-affinity', '--mtp-window', '--ple-inflight', '--adapt-swaps',
  '--resident-budget-gib', '--checkpoint-pool-mib', '--vram-reserve-mib', '--ram-reserve-mib',
  '--conversation-cache-mib', '--conversation-cache-slots', '--conversation-cache-min-free-mib',
  '--conversation-cache-disk-mib', '--conversation-cache-disk-min-tokens', '--conversation-cache-dir',
  '--expert-cache', '--ple-io', '--conversation-cache-page-lock', '--conversation-cache-eviction',
  '--conversation-cache-park-mode', '--conversation-cache-min-tokens', '--conversation-idle-seconds',
]);
const serverConsumed = new Set([
  '--host', '--port', '--alias', '--vision', '--fit-max-tokens', '--reasoning-effort', '--answer-room',
]);
const identity = file => { try { const s = statSync(file); return [file, s.size, s.mtimeMs, s.ctimeMs]; } catch { return [file]; } };
const flagsIn = text => new Set(String(text).match(/--[a-z][a-z0-9-]*/g) ?? []);
const flagName = word => word.split('=', 1)[0];
function groups(args) {
  const result = [];
  for (const word of args) {
    if (word.startsWith('--') || !result.length) result.push([word]);
    else result.at(-1).push(word);
  }
  return result;
}
function remember(cache, key, value, limit) {
  if (cache.size >= limit) cache.delete(cache.keys().next().value);
  cache.set(key, structuredClone(value));
}
function compatibilityError(message) {
  return Object.assign(new Error(`引擎参数兼容检查失败：${message}`), { code: 'BASALT_LAUNCH_INCOMPATIBLE' });
}

export function createBasaltLaunchAdapter(runCommand) {
  const capabilities = new Map(), validated = new Map();
  const describe = createBasaltModelCapabilities(runCommand);
  async function run(executable, args, signal) {
    try {
      const result = await runCommand(executable, args, {
        cwd: dirname(dirname(executable)), windowsHide: true, timeout: 20000, maxBuffer: 2 * 1024 ** 2, signal,
      });
      return { ...result, ok: true };
    } catch (error) {
      signal?.throwIfAborted();
      if (typeof error.code !== 'number') throw error;
      return { stdout: error.stdout ?? '', stderr: error.stderr ?? '', ok: false };
    }
  }
  async function adapt({ executable, model, generatedArgs, extraArgs = [], signal, strictFlags = [], allowKvFallback = true }) {
    signal?.throwIfAborted();
    const root = dirname(dirname(executable));
    const binaryKey = JSON.stringify([identity(executable), identity(join(root, 'data', 'flags.toml')), identity(join(root, 'serve', 'config.py'))]);
    const key = JSON.stringify([binaryKey, identity(model.path), model.architecture, generatedArgs, extraArgs, strictFlags, allowKvFallback]);
    if (validated.has(key)) return structuredClone(validated.get(key));
    let caps = capabilities.get(binaryKey);
    if (!caps) {
      try {
        let native = await run(executable, ['--list-flags'], signal);
        let nativeFlags = flagsIn([native.stdout, native.stderr].join("\n"));
        if (!native.ok || !['--model', '--gpu-plan', '--help'].every(flag => nativeFlags.has(flag))) {
          native = await run(executable, ['--help'], signal);
          nativeFlags = flagsIn(`${native.stdout}\n${native.stderr}`);
        }
        const server = await run(executable, ['serve', '--help'], signal);
        const serverFlags = flagsIn(`${server.stdout}\n${server.stderr}`);
        if (!native.ok || !['--model', '--gpu-plan', '--help'].every(flag => nativeFlags.has(flag))
            || !server.ok || !['--host', '--port', '--model'].every(flag => serverFlags.has(flag))) {
          return { args: [...generatedArgs, ...extraArgs], omittedFlags: [], verified: false,
            notes: ['当前引擎未提供可验证的参数列表，保留原参数；启动失败时请检查引擎运行组件。'] };
        }
        caps = { native: [...nativeFlags], server: [...serverFlags] };
        remember(capabilities, binaryKey, caps, 16);
      } catch (error) {
        signal?.throwIfAborted();
        return { args: [...generatedArgs, ...extraArgs], omittedFlags: [], verified: false,
          notes: [`暂不能检查引擎参数，保留原参数：${error.message.split('\n')[0].slice(0, 240)}`] };
      }
    }
    const nativeFlags = new Set(caps.native), serverFlags = new Set(caps.server);
    const extra = groups(extraArgs), customFlags = new Set(extra.map(group => flagName(group[0])));
    const strict = new Set(strictFlags), omittedFlags = [], notes = [], valueOverrides = {};
    let generated = groups(generatedArgs.slice(2));
    const modelCaps = await describe({ executable, model, signal });
    function negotiateKv(formats) {
      const group = [...generated, ...extra].findLast(group => flagName(group[0]) === '--kv');
      const requested = group?.[1] ?? group?.[0].split('=')[1];
      if (!requested || !formats || formats.supported.includes(requested)) return false;
      const selected = compatibleBasaltKv(requested, formats);
      if (!allowKvFallback || strict.has('--kv') || !selected) {
        throw compatibilityError(`此模型不支持 KV 精度 ${requested}，可用精度：${formats.supported.join('、')}。`);
      }
      for (const item of [...generated, ...extra]) if (flagName(item[0]) === '--kv') item.splice(0, item.length, '--kv', selected);
      valueOverrides.kv = selected;
      notes.push(`当前模型与引擎不支持 KV 精度 ${requested}，本次自动使用 ${selected}；保留所选上下文，缓存精度不降低。`);
      return true;
    }
    negotiateKv(modelCaps.kv);
    function omit(flag) {
      if (!optional.has(flag) || customFlags.has(flag) || strict.has(flag)) {
        throw compatibilityError(`${model.architecture || '此模型'} 不接受 ${flag}；请调整对应设置或更换兼容引擎。`);
      }
      generated = generated.filter(group => flagName(group[0]) !== flag);
      omittedFlags.push(flag);
    }
    for (const group of [...generated, ...extra]) {
      const flag = flagName(group[0]);
      if (!nativeFlags.has(flag) && !serverFlags.has(flag)) omit(flag);
    }
    // Server and native --vision have different arities. The other server-only
    // options must not be passed into the native parser (host/port, alias, etc.).
    function nativeWords() {
      return [...generated, ...extra].flatMap(group => {
        const flag = flagName(group[0]);
        if (flag === '--vision') {
          const mode = group[1] ?? group[0].split('=')[1];
          return ['off', 'no'].includes(mode) ? [] : [mode === 'dynamic' ? '--vision' : '--vision-external'];
        }
        return serverConsumed.has(flag) || serverFlags.has(flag) && !nativeFlags.has(flag) ? [] : group;
      });
    }
    // --gpu-plan is a second guard if malformed custom options consume --help.
    // A successful trailing --help exits in parsing, before GPU allocation.
    for (let attempt = 0; attempt <= optional.size; attempt++) {
      signal?.throwIfAborted();
      const result = await run(executable, ['--model', model.path, '--gpu-plan', ...nativeWords(), '--help'], signal);
      const output = `${result.stderr ?? ''}\n${result.stdout ?? ''}`;
      if (!result.ok && negotiateKv(parseBasaltKvFormats(output))) continue;
      const unknown = /(?:unknown (?:argument|option|flag)|unrecognized (?:arguments?|options?)|unsupported (?:argument|option|flag)):?\s+['"]?(--[a-z][a-z0-9-]*)\b/i.exec(output);
      if (!result.ok && unknown) {
        if (omittedFlags.includes(unknown[1])) throw compatibilityError(`无法排除不兼容参数 ${unknown[1]}。`);
        omit(unknown[1]); continue;
      }
      if (!result.ok) {
        const reason = output.split(/\r?\n/).find(line => /error:|invalid|unsupported/i.test(line));
        throw compatibilityError((reason || output.trim() || '原生参数检查未通过。').slice(0, 900));
      }
      signal?.throwIfAborted();
      if (omittedFlags.length) notes.push(`已按实际引擎和 ${model.architecture || '当前模型'} 架构跳过不适用参数：${omittedFlags.join('、')}；上下文和 KV 精度保持不变。`);
      const answer = { args: [...generatedArgs.slice(0, 2), ...generated.flat(), ...extra.flat()], omittedFlags, valueOverrides,
        kvFormats: modelCaps.kv, verified: true, notes };
      remember(validated, key, answer, 128);
      return answer;
    }
    throw compatibilityError('参数检查超过允许次数。');
  }
  adapt.describe = describe;
  return adapt;
}

/** Apply negotiated values to real ports and subsequent memory-plan probes too. */
export function applyBasaltLaunchValues(args, compatibility) {
  const overrides = compatibility?.valueOverrides ?? {};
  const result = [];
  for (const group of groups(args)) {
    const key = flagName(group[0]) === '--kv' ? 'kv' : null;
    result.push(...(key && overrides[key] != null ? ['--kv', String(overrides[key])] : group));
  }
  return result;
}

// Optional server defaults change between builds. Probe the selected binary
// once, before stopping the current model; incomplete help is not a veto.
export function createServerCapabilities(runCommand) {
  const cache = new Map();
  return async (engine, executable, signal) => {
    if (!executable || !['llama.cpp', 'koboldcpp'].includes(engine)) return null;
    signal?.throwIfAborted();
    const key = JSON.stringify([engine, identity(executable)]);
    if (cache.has(key)) return cache.get(key);
    let result;
    try {
      result = await runCommand(executable, ['--help'], { cwd: dirname(executable), windowsHide: true, signal,
        timeout: 8000, maxBuffer: 4 * 1024 ** 2 });
    } catch (error) {
      signal?.throwIfAborted();
      if (typeof error.code !== 'number') return null;
      result = error;
    }
    signal?.throwIfAborted();
    const help = [result.stdout, result.stderr].join('\n');
    const flags = flagsIn(help);
    if (!['--model', '--host', '--port', engine === 'llama.cpp' ? '--ctx-size' : '--contextsize'].every(f => flags.has(f))) return null;
    const caps = Object.freeze({
      fit: flags.has('--fit'), target: flags.has('--fit-target'), metrics: flags.has('--metrics'),
      contbatch: flags.has('--contbatch'), parallelRequests: flags.has('--parallelrequests'),
      parallelCount: /--parallelrequests[= ]+\[?(?:[A-Z_]{1,40}|<\w+>)(?:\]|\s|$)/.test(help),
    });
    if (cache.size >= 16) cache.delete(cache.keys().next().value);
    cache.set(key, caps);
    return caps;
  };
}

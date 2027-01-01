/** Ask the selected binary about this model without allocating model weights. */
import { statSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';

export function basaltModelFlags(metadata, architecture, available) {
  const section = /^\[engine\]\s*\r?\n([\s\S]*?)(?=^\[|$(?![\s\S]))/m.exec(metadata)?.[1];
  if (!section || !architecture) return null;
  const rejected = new Set();
  let declarations = 0;
  for (const line of section.split(/\r?\n/)) {
    const row = /^([a-z][a-z0-9-]*)\.flag\s*=\s*\{(.*)\}\s*$/.exec(line);
    if (!row) continue;
    declarations++;
    const models = /\bmodels\s*=\s*\[([^\]]*)\]/.exec(row[2]);
    if (models && ![...models[1].matchAll(/"([^"]+)"/g)].some(m => m[1] === architecture)) rejected.add('--' + row[1]);
  }
  return declarations > 0 ? available.filter(flag => !rejected.has(flag)) : null;
}

export function parseBasaltKvFormats(output) {
  const match = /--kv[^\r\n]*?invalid value;\s*accepted:\s*([^\r\n]+)/i.exec(String(output));
  if (!match) return null;
  const supported = [], text = match[1];
  let defaultValue;
  for (const item of text.split(',')) {
    const value = /^\s*([a-z][a-z0-9_]*)\b/i.exec(item)?.[1]?.toLowerCase();
    if (!value || supported.includes(value)) continue;
    supported.push(value);
    if (/\(default\)/i.test(item)) defaultValue = value;
  }
  return supported.length ? { supported, default: defaultValue ?? supported[0] } : null;
}

const bits = { nvfp4: 4, k8v4: 4, k8v5: 4, q4_0: 4, fp8: 8, int8: 8, q8_0: 8, fp16: 16, f16: 16, bf16: 16, f32: 32, fp32: 32 };
export function compatibleBasaltKv(requested, formats) {
  if (!formats?.supported?.length || formats.supported.includes(requested)) return requested;
  // A minimum precision is preserved. Never solve incompatibility by silently
  // lowering precision, nor translate a typo into an unrelated format.
  if (!bits[requested]) return null;
  const allowed = formats.supported.filter(value => bits[value] >= bits[requested]).sort((a, b) => bits[a] - bits[b]);
  return allowed.includes(formats.default) && bits[formats.default] === bits[allowed[0]] ? formats.default : allowed[0] ?? null;
}

const identity = file => { try { const s = statSync(file); return [file, s.size, s.mtimeMs, s.ctimeMs]; } catch { return [file]; } };
export function createBasaltModelCapabilities(runCommand) {
  const cache = new Map();
  return async ({ executable, model, signal }) => {
    signal?.throwIfAborted();
    const table = join(dirname(dirname(executable)), 'data', 'flags.toml');
    const key = JSON.stringify([identity(executable), identity(table), identity(model.path), model.architecture]);
    if (cache.has(key)) return structuredClone(cache.get(key));
    const invoke = async args => {
      try { return await runCommand(executable, args, { cwd: dirname(dirname(executable)), windowsHide: true,
        timeout: 20000, maxBuffer: 2 * 1024 ** 2, signal }); }
      catch (error) { signal?.throwIfAborted(); if (typeof error.code !== 'number') throw error; return error; }
    };
    try {
      // --help exits before finish_flags(), so the old trailing-help check
      // never actually validated --kv. An intentionally invalid value reaches
      // the architecture's parser and returns its accepted list before CUDA.
      const result = await invoke(['--model', model.path, '--gpu-plan', '--kv', '__aibox_capability_probe__']);
      const kv = parseBasaltKvFormats(`${result.stderr ?? ''}\n${result.stdout ?? ''}`);
      const help = await invoke(['--model', model.path, '--gpu-plan', '--help']);
      let flags = [...new Set(`${help.stdout ?? ''}\n${help.stderr ?? ''}`.match(/--[a-z][a-z0-9-]*/g) ?? [])];
      let flagsVerified = false;
      try {
        const scoped = basaltModelFlags(readFileSync(table, 'utf8'), model.architecture, flags);
        if (scoped) { flags = scoped; flagsVerified = flags.includes('--model') && flags.includes('--gpu-plan'); }
      } catch { /* A legacy build without a table still gets native value validation. */ }
      signal?.throwIfAborted();
      const value = { kv, flags, verified: !!kv, flagsVerified };
      // Failed/timed-out probes must be retried rather than becoming capabilities.
      if (kv) { if (cache.size >= 128) cache.delete(cache.keys().next().value); cache.set(key, structuredClone(value)); }
      return value;
    } catch (error) {
      signal?.throwIfAborted();
      return { kv: null, flags: [], verified: false, flagsVerified: false, note: `暂不能读取模型能力：${error.message.split('\n')[0].slice(0, 240)}` };
    }
  };
}

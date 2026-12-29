import { existsSync, readFileSync, writeFileSync, renameSync, mkdirSync, readdirSync, statSync, symlinkSync } from 'node:fs';
import { mkdir, rm, rename, copyFile } from 'node:fs/promises';
import { dirname, join, resolve, isAbsolute, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { randomUUID, createHash } from 'node:crypto';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { downloadVerified, extract, installEngine as installBasalt, compareEngineVersions, updateDecision, engineAsset } from './basalt-updates.mjs';
import { OPTIONAL_ENGINES, isBasaltFamily, kvCapability, engineHardwareIssue } from './basalt-engine-catalog.mjs';
import { optionalEngineLauncher, prepareOptionalEngine, installSourceEngine } from './basalt-optional-engines.mjs';
import { getDownloadEngine } from './basalt-transfer.mjs';
import { discoverServiceModels } from './basalt-service-engine.mjs';
import { releaseList, updateCheckError } from './basalt-release-check.mjs';
const execute = promisify(execFile), APP_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
export const ENGINE_DEFINITIONS = [
  ...OPTIONAL_ENGINES,
  {
    "id": "strata",
    "name": "Strata",
    "repo": "Niko1221/Strata",
    "formats": [
      "gguf",
      "strata"
    ],
    "program": "strata.exe",
    "summary": "低显存混合推理，原生模型包",
    "description": "面向消费级设备，支持原生模型包及兼容 GGUF、CPU/GPU 混合推理。",
    "backends": ["CUDA 13", "CUDA 12", "HIP", "SYCL", "CPU"]
  },
  {
    "id": "llama.cpp",
    "name": "llama.cpp",
    "repo": "ggml-org/llama.cpp",
    "formats": [
      "gguf"
    ],
    "program": "llama-server.exe",
    "summary": "通用 GGUF，CPU 与多种显卡",
    "description": "C/C++ 轻量推理，支持 GGUF、CPU、CUDA 和 Vulkan 等后端。",
    "backends": ["CUDA 13", "CUDA 12", "Vulkan", "CPU"]
  },
  {
    "id": "ollama",
    "name": "Ollama",
    "repo": "ollama/ollama",
    "formats": [
      "gguf"
    ],
    "program": "ollama.exe",
    "summary": "本机模型管理，开箱即用",
    "description": "本机服务与模型管理；导入 GGUF 会创建一份模型副本。",
    "backends": ["Ollama 服务", "CPU/GPU 自动"]
  },
  {
    "id": "koboldcpp",
    "name": "KoboldCpp",
    "repo": "LostRuins/koboldcpp",
    "formats": [
      "gguf"
    ],
    "program": "koboldcpp.exe",
    "summary": "单文件运行，聊天与创作",
    "description": "单个可执行文件运行 GGUF，支持 CPU/GPU、聊天、创作和多模态扩展。",
    "backends": ["CUDA", "Vulkan", "CPU"]
  },
  {
    "id": "basalt",
    "name": "Basalt",
    "repo": "jesdga95/basalt",
    "formats": [
      "basalt"
    ],
    "program": "basalt.exe",
    "summary": "专家缓存与卸载，原生模型包",
    "description": "面向混合专家模型，使用 .basalt 模型包及专家缓存。原生主内核仅支持 CUDA Blackwell sm_120，CPU 仅用于专家辅助；RTX 30/40 系列需选择对应兼容分支。",
    "backends": ["CUDA Blackwell sm_120", "CPU 仅专家辅助", "专家缓存"]
  },
  {
    "id": "ktransformers",
    "name": "KTransformers",
    "repo": "kvcache-ai/ktransformers",
    "formats": [
      "safetensors",
      "gguf"
    ],
    "summary": "CPU/GPU 协同，超大 MoE",
    "description": "通过 CPU/GPU 异构计算与专家卸载运行大型 MoE；连接已部署的兼容服务。",
    "port": 30000,
    "service": true,
    "program": "",
    "endpoint": "http://127.0.0.1:30000"
  },
  {
    "id": "sglang",
    "name": "SGLang",
    "repo": "sgl-project/sglang",
    "formats": [
      "safetensors"
    ],
    "summary": "前缀缓存，高并发推理",
    "description": "面向大语言与多模态模型，擅长前缀复用、高吞吐和智能体负载。",
    "port": 30000,
    "service": true,
    "program": "",
    "endpoint": "http://127.0.0.1:30000"
  },
  {
    "id": "exllamav3",
    "name": "ExLlamaV3",
    "repo": "turboderp-org/exllamav3",
    "formats": [
      "exl3",
      "safetensors"
    ],
    "summary": "EXL3 低比特量化，消费级显卡",
    "description": "消费级 CUDA/ROCm 显卡推理，支持 EXL3 量化与并行；官方推荐 TabbyAPI 服务。",
    "port": 5000,
    "service": true,
    "program": "",
    "endpoint": "http://127.0.0.1:5000"
  },
  {
    "id": "lmdeploy",
    "name": "LMDeploy",
    "repo": "InternLM/lmdeploy",
    "formats": [
      "safetensors"
    ],
    "summary": "TurboMind 加速，量化与多模态",
    "description": "提供 TurboMind / PyTorch 后端，支持量化、批处理和视觉语言模型部署。",
    "port": 23333,
    "service": true,
    "program": "",
    "endpoint": "http://127.0.0.1:23333"
  },
  {
    "id": "radiance",
    "name": "Radiance",
    "repo": "adamczhang/Brilliance",
    "formats": ["rad"],
    "summary": "AMD Radiance，Windows Brilliance 适配",
    "description": "上游位于 codeberg.org/StillDeadcode/radiance；Windows 发行版 Brilliance 面向 AMD RDNA4 / R9700，使用 .rad 模型。",
    "port": 8000,
    "notice": "Radiance 原生上游使用 Linux / AMD；Windows 版由 adamczhang/Brilliance 维护。",
    "program": "radiance.exe",
    "endpoint": "http://127.0.0.1:8000"
  },
  {
    "id": "powerinfer",
    "name": "PowerInfer",
    "repo": "Tiiny-AI/PowerInfer",
    "formats": [
      "gguf"
    ],
    "summary": "激活稀疏，CPU/GPU 协同",
    "description": "包内为经典 Windows CPU 版本，仅支持其对应的 Llama / Falcon 模型和旧量化格式。不能加载 Qwen4、PLE 或 IQ 系列模型；不支持图片与工具调用。",
    "port": 8080,
    "program": "server.exe",
    "endpoint": "http://127.0.0.1:8080"
  },
  {
    "id": "warp",
    "name": "WARP",
    "repo": "sqliteai/warp",
    "formats": [
      "waste",
      "warp"
    ],
    "summary": "磁盘专家流式加载，节省内存",
    "description": "C 语言轻量运行时，按需从磁盘读取 MoE 专家，以有界内存缓存运行大型模型。",
    "port": 8080,
    "service": true,
    "program": "",
    "endpoint": "http://127.0.0.1:8080"
  },
  {
    "id": "zwaan",
    "name": "Zwaan Inference",
    "repo": "zwaan-labs/zwaan-inference",
    "formats": [
      "gguf"
    ],
    "summary": "硬件自适应，分层内存管理",
    "description": "需要先在 Linux / WSL 部署并启动 zwaand 服务；Windows 安装包未包含可直接运行的 Zwaan 引擎。原生后端主要支持 Qwen2，Qwen4 需要另行配置 reference 后端。",
    "notice": "安装 Basalt 不会启动 Zwaan。可连接已部署的本机服务；Qwen4 已准备模型可直接选择 Strata。",
    "port": 8080,
    "service": true,
    "program": "",
    "endpoint": "http://127.0.0.1:8080"
  },
  {
    "id": "cheetah",
    "name": "Cheetah",
    "repo": "DA3M0/Cheetah",
    "formats": [
      "safetensors",
      "cheetah"
    ],
    "summary": "显存/内存/磁盘分层，CPU/Vulkan",
    "description": "Rust/C 本地推理，使用 Safetensors 准备目录；Ant 分层管理显存、内存和磁盘。",
    "port": 8080,
    "service": true,
    "program": "",
    "endpoint": "http://127.0.0.1:8080"
  }
];
export const engineDefinition = id => { const def = ENGINE_DEFINITIONS.find(e => e.id === id); if (!def) throw new Error('请选择支持的推理引擎。'); return def; };
export { compareEngineVersions };
export function describeEngineError(error) {
  const code = error?.cause?.code || error?.code || '';
  if (/timeout|timed out|aborted|TimeoutError/i.test(`${error?.name} ${error?.message} ${code}`)) return updateCheckError(error);
  if (/fetch failed|ECONNREFUSED|ENOTFOUND|ETIMEDOUT|UND_ERR|ECONNRESET/i.test(`${error?.message} ${code}`)) return `无法连接版本服务器，请检查网络或代理后重试${code ? `（${code}）` : ''}。已内置的引擎仍可离线使用。`;
  return error?.message || '引擎操作失败，请查看日志。';
}
export function recommendEngine(format, preferred) {
  if (preferred && ENGINE_DEFINITIONS.find(e => e.id === preferred)?.formats.includes(format)) return preferred;
  return ({ basalt: 'basalt', strata: 'strata', rad: 'radiance', safetensors: 'sglang', exl3: 'exllamav3', cheetah: 'cheetah', waste: 'warp', warp: 'warp' })[format] || 'llama.cpp';
}
function findProgram(root, names, depth = 0) {
  let entries;
  // Installation rollback can remove a package while the UI polls its state.
  // Never walk source/dependency scratch trees looking for engine executables.
  try {
    for (const name of names) { const p = join(root, name); try { if (statSync(p).isFile()) return p; } catch (error) { if (!['ENOENT','ENOTDIR','EACCES','EPERM'].includes(error.code)) throw error; } }
    if (depth >= 4) return null;
    entries = readdirSync(root, { withFileTypes: true });
  } catch (error) { if (['ENOENT','ENOTDIR','EACCES','EPERM'].includes(error.code)) return null; throw error; }
  for (const entry of entries) if (entry.isDirectory() && !['.venv', 'node_modules', '.git', '.basalt-git', 'python-deps'].includes(entry.name) && !entry.name.includes('.staging-')) { const p = findProgram(join(root, entry.name), names, depth + 1); if (p) return p; }
  return null;
}
export function validateEngineConfig(input, def) {
  const config = {};
  if (input.executable !== undefined) {
    const path = String(input.executable).trim().replace(/^"(.*)"$/, '$1');
    if (path && (!isAbsolute(path) || !existsSync(path) || !statSync(path).isFile() || !/\.exe$/i.test(path))) throw new Error('请选择存在的引擎 EXE 文件。');
    config.executable = path;
  }
  if (input.endpoint !== undefined) {
    const url = new URL(input.endpoint || def.endpoint || 'http://127.0.0.1:11434');
    if (url.protocol !== 'http:' || !['localhost', '127.0.0.1', '[::1]'].includes(url.hostname) || url.username || url.password || url.search || url.hash || url.pathname !== '/') throw new Error('引擎服务地址必须是本机 HTTP 地址，例如 http://127.0.0.1:11434。');
    config.endpoint = url.origin;
  }
  if (input.mode !== undefined) { if (!['managed', 'service'].includes(input.mode) || input.mode === 'service' && def.id !== 'ollama' && !def.service || def.service && input.mode !== 'service') throw new Error('此引擎请使用本机服务连接模式。'); config.mode = input.mode; }
  for (const [key, min, max] of [['gpuLayers', 0, 999], ['threads', 1, 512], ['batch', 16, 8192]]) if (input[key] !== undefined) {
    if (key === 'gpuLayers' && input[key] === 'auto') { config[key] = 'auto'; continue; }
    const n = Number(input[key]); if (!Number.isInteger(n) || n < min || n > max) throw new Error(`${{gpuLayers:'显卡加载层数',threads:'处理器线程数',batch:'批量大小'}[key]} 超出允许范围。`); config[key] = n;
  }
  if (input.serviceModel !== undefined) { const value = String(input.serviceModel).trim(); if (value.length > 240 || /[\x00-\x1f]/.test(value)) throw new Error('服务模型 ID 无效。'); config.serviceModel = value; }
  if (input.apiKey !== undefined && input.apiKey !== '') { const value = String(input.apiKey); if (value.length > 4096 || /[\r\n]/.test(value)) throw new Error('服务密钥无效。'); config.apiKey = value; }
  if (input.clearApiKey === true) config.apiKey = '';
  if (input.version !== undefined) config.version = String(input.version).slice(0, 60);
  if (input.backend !== undefined) { if (def.id !== 'llama.cpp' || !['auto', 'cpu', 'cuda12', 'cuda13', 'vulkan'].includes(input.backend)) throw new Error('请选择有效的 llama.cpp 计算后端。'); config.backend = input.backend; }
  if (input.variant !== undefined) { if (def.id !== 'strata' || !['standard','q4_lite'].includes(input.variant)) throw new Error('请选择有效的 Strata 引擎规格。'); config.variant = input.variant; }
  return config;
}
export async function verifyEngineOptions(id, program, config, runExecutable = execute) {
  if (id === 'qengine' || id === 'polystrata') return prepareOptionalEngine(engineDefinition(id), null, program, { verifyOnly: true, runExecutable });
  if (id === 'strata') { if (!existsSync(join(dirname(program), 'engine-component.json'))) throw new Error('Strata 更新包缺少官方组件清单，已保留原引擎。'); return; }
  if (id === 'radiance') { if (!radianceScript(program)) throw new Error('Radiance Windows 包缺少 serve.ps1，已保留原引擎。'); return; }
  if (id === 'powerinfer') { const result=await runExecutable(program,['--help'],{cwd:dirname(program),windowsHide:true,timeout:30000,maxBuffer:1024**2});const text=`${result.stdout}${result.stderr}`;if(!text.includes('--model')||!text.includes('--parallel'))throw new Error('PowerInfer 启动参数验证失败。');return; }
  await runExecutable(program, ['--version'], { cwd: dirname(program), windowsHide: true, timeout: 30000, maxBuffer: 1024 ** 2 });
  const help = await runExecutable(program, id === 'seppia' ? ['serve', '--help'] : ['--help'], { cwd: dirname(program), windowsHide: true, timeout: 30000, maxBuffer: 4 * 1024 ** 2 });
  const text = String(help.stdout || '') + String(help.stderr || '');
  const required = id === 'seppia' ? ['--ctx', '--host', '--port', '--model-id', '--kv-grow', '--kv-host-budget'] : id === 'llama.cpp' ? ['--model', '--ctx-size', '--n-gpu-layers', '--parallel', '--host', '--port', '--alias', '--jinja', ...(config.threads ? ['--threads'] : []), ...(config.batch ? ['--batch-size'] : [])] : id === 'koboldcpp' ? ['--model', '--contextsize', '--gpulayers', '--host', '--port', '--quiet', ...(text.includes('--contbatch') ? ['--contbatch'] : ['--parallelrequests']), ...(config.threads ? ['--threads'] : [])] : id === 'ollama' ? ['serve', 'create'] : [];
  const missing = required.filter(flag => !text.includes(flag));
  if (missing.length) throw new Error(`新引擎缺少当前加载选项 ${missing.join('、')}，已保留原引擎和参数。`);
}
export function buildEngineArgs(id, model, options, port, config = {}) {
  if (engineDefinition(id).service) throw new Error('此引擎通过本机服务连接，不支持 llama.cpp 启动参数。');
  config = { ...config, ...model.engineOptions?.[id] };
  for (const key of ['threads', 'batch', 'ubatch', 'flashAttention', 'cacheK', 'cacheV', 'mmap', 'mlock', 'cpuMoe', 'draftMax']) if (options[key] !== undefined) config[key] = options[key];
  const context = options.context ?? model.max_context ?? 8192, vision = ['yes', 'on', 'gpu', 'cpu'].includes(options.vision ?? (model.vision_default ? 'yes' : 'no'));
  const parallel = Math.max(1, Math.min(6, Number(options.parallel ?? model.max_running) || 1));
  const mmproj = options.mmproj || model.companions?.mmproj, ple = options.ple || model.companions?.ple, mtp = options.mtpPath || model.companions?.mtp;
  const caps = options.serverCaps;
  const layers = options.gpuLayers ?? config.gpuLayers ?? 'auto';
  if (id === 'seppia') return ['serve', model.path, '--host', '127.0.0.1', '--port', String(port), '--model-id', model.alias, '--ctx', String(context), '--kv-grow', 'on', '--kv-host-budget', 'auto', '--quant', 'kv=int8', '--vision', vision ? 'on' : 'off', ...(config.prefill ? ['--prefill-chunk', String(config.prefill)] : [])];
  if (id === 'ollama') return ['serve'];
  if (id === 'koboldcpp') {
    const args = ['--model', model.path, '--host', '127.0.0.1', '--port', String(port), '--contextsize', String(context), '--quiet'];
    if (!caps || caps.contbatch) args.push('--contbatch', String(parallel));
    else if (caps.parallelRequests && parallel > 1) {
      args.push('--parallelrequests');
      if (caps.parallelCount) args.push(String(parallel));
    }
    if (layers !== 'auto') args.push('--gpulayers', String(layers)); else args.push('--autofit');
    if (layers === 0 || options.hardwareBackend === 'cpu') args.push('--usecpu');
    else if (options.hardwareBackend === 'cuda') args.push('--usecuda');
    else if (options.hardwareBackend === 'vulkan') args.push('--usevulkan');
    if (vision && mmproj) args.push('--mmproj', mmproj);
    if (config.threads) args.push('--threads', String(config.threads));
    return args;
  }
  const args = ['--model', model.path, '--host', '127.0.0.1', '--port', String(port), '--alias', model.alias, '--ctx-size', String(context), '--parallel', String(parallel), '--n-gpu-layers', String(layers)];
  if (id === 'llama.cpp') { args.push('--jinja'); if (!caps || caps.metrics) args.push('--metrics'); }
  if (vision && mmproj) args.push('--mmproj', mmproj);
  if (config.threads) args.push('--threads', String(config.threads));
  if (config.batch) args.push('--batch-size', String(config.batch));
  if (id === 'llama.cpp') {
    if (layers === 'auto' && (!caps || caps.fit)) {
      args.push('--fit', 'on');
      if (!caps || caps.target) args.push('--fit-target', String(options.vramReserve ?? config.vramReserve ?? 512));
    }
    if (!config.batch) args.push('--batch-size', String(options.batch ?? 512));
    if (!config.ubatch) args.push('--ubatch-size', String(options.ubatch ?? 128));
    if (config.ubatch) args.push('--ubatch-size', String(config.ubatch));
    if (config.flashAttention) args.push('--flash-attn', config.flashAttention);
    if (config.cacheK) args.push('--cache-type-k', config.cacheK);
    if (config.cacheV) args.push('--cache-type-v', config.cacheV);
    if (config.mmap === false) args.push('--no-mmap');
    if (config.mlock) args.push('--mlock');
    if (config.cpuMoe) args.push('--cpu-moe');
    if (mtp && config.draftMax) args.push('--model-draft', mtp, '--draft-max', String(config.draftMax));
  }
  // Strata's separate native packs use its main engine's --model argument. Auxiliary inputs remain explicit.
  if (id === 'strata' && ple) args.push('--ple', ple);
  if (id === 'strata' && mtp && model.drafting_default !== false) args.push('--model-draft', mtp);
  return args;
}

export function createEngineManager({ directory, legacyEngine = () => '', hardwareProbe = () => [], fetcher = fetch, runExecutable = execute, extractArchive = extract, changed = () => {}, bundledRoot = join(APP_ROOT, 'engines') }) {
  mkdirSync(directory, { recursive: true });
  const file = join(directory, 'engines.json'); let saved = {};
  try { saved = JSON.parse(readFileSync(file, 'utf8')); } catch {}
  saved.configs ??= {}; saved.defaultEngine ??= 'llama.cpp';
  const checks = new Map(), probes = new Map(), versions = new Map();
  const reports = new Map(), jobs = new Map(), aborts = new Map(), serviceStatus = new Map();
  // Earlier update jobs replaced the packaged paging build with an unmodified
  // copy of the same release. Only repair that managed, same-version selection.
  // A newer release or a user-specified executable always takes precedence.
  const adaptive = (() => {
    try {
      const folder = join(bundledRoot, 'basalt');
      const manifest = JSON.parse(readFileSync(join(folder, 'gpu-first-build.json'), 'utf8'));
      if (!/^basalt-kv-adaptive-[a-f0-9]+\.exe$/i.test(manifest.binary)) return null;
      const path = join(folder, 'bin', manifest.binary);
      if (JSON.parse(readFileSync(path + '.kv.json', 'utf8')).gpuFirstPaging !== 1 || !existsSync(path)) return null;
      return { path, version: manifest.version };
    } catch { return null; }
  })();
  const preferPaging = c => adaptive && compareEngineVersions(c.version, adaptive.version) === 0
    && resolve(c.executable || '.').toLowerCase().startsWith(resolve(directory, 'packages', 'basalt').toLowerCase() + sep)
    && /[\\/]basalt\.exe$/i.test(c.executable) && !existsSync(c.executable + '.kv.json');
  const persist = () => { writeFileSync(file + '.tmp', JSON.stringify(saved, null, 2)); renameSync(file + '.tmp', file); changed(); };
  function executable(id) {
    const def = engineDefinition(id), config = saved.configs[id] ?? {};
    if (def.service && !def.installableService) return null;
    if (id === 'basalt' && preferPaging(config)) return adaptive.path;
    if (config.executable && existsSync(config.executable)) return config.executable;
    if (id === 'strata' && config.variant === 'q4_lite') {
      const names = ['strata.exe', 'strata-q4-lite.exe'];
      return findProgram(join(directory, 'packages', 'strata-q4-lite'), names)
        || findProgram(join(process.env.LOCALAPPDATA || '', 'Strata', 'components', 'shapes', 'q4_lite', 'engine'), names);
    }
    try {
      const components = JSON.parse(readFileSync(join(bundledRoot, 'installed-components.json'), 'utf8').replace(/^\uFEFF/, ''));
      const selected = id === 'llama.cpp' ? components[`llama-${selectedBackend()}`] : components[id];
      if (typeof selected === 'string' && existsSync(selected) && statSync(selected).isFile()) return selected;
    } catch {}
    if (id === 'basalt') {
      const old = legacyEngine();
      if (adaptive && (!old || resolve(old) === resolve(bundledRoot, 'basalt', 'bin', 'basalt.exe'))) return adaptive.path;
      if (old && existsSync(old)) return old;
    }
    const names = id === 'strata' ? ['strata.exe', 'strata-server.exe', 'strata-q4-lite.exe'] : [def.program];
    if (id === 'llama.cpp') {
      const backend = selectedBackend();
      const selected = [join(directory, 'packages', id, backend), join(bundledRoot, id, backend)].map(root => findProgram(root, names)).find(Boolean);
      if (selected) return selected;
      // The compact edition ships CPU at llama.cpp/llama-server.exe,
      // alongside the CUDA and Vulkan subdirectories, not in cpu/.
      if (backend === 'cpu') {
        const cpu = join(bundledRoot, id, def.program);
        try { if (statSync(cpu).isFile()) return cpu; } catch {}
      }
      if (saved.configs[id]?.backend && saved.configs[id].backend !== 'auto') return null;
    }
    const local = findProgram(join(directory, 'packages', id), names); if (local) return local;
    const bundled = findProgram(join(bundledRoot, id), names); if (bundled) return bundled;
    if (OPTIONAL_ENGINES.some(e => e.id === id)) return null;
    const candidates = id === 'ollama' ? [join(process.env.LOCALAPPDATA || '', 'Programs', 'Ollama', 'ollama.exe')] : [];
    for (const dir of (process.env.PATH || '').split(';')) candidates.push(join(dir, def.program));
    return candidates.find(p => existsSync(p) && statSync(p).isFile()) ?? null;
  }
  function selectedBackend(explicit = saved.configs['llama.cpp']?.backend) {
    if (explicit && explicit !== 'auto') return explicit;
    const cards = hardwareProbe();
    if (cards.some(card => /nvidia|cuda/i.test(`${card.vendor || ''} ${card.name || ''} ${card.backend || ''}`))) return 'cuda13';
    return cards.length ? 'vulkan' : 'cpu';
  }
  const config = id => ({ gpuLayers: 'auto', threads: Math.max(1, Math.min(8, Number(process.env.NUMBER_OF_PROCESSORS) || 4)), mode: engineDefinition(id).service ? 'service' : 'managed', endpoint: engineDefinition(id).endpoint || 'http://127.0.0.1:11434', serviceModel: '', ...(id === 'llama.cpp' ? { backend: 'auto' } : {}), ...saved.configs[id] });
  function discoveredVersion(path) {
    if (!path) return null;
    const candidates = [dirname(path), dirname(dirname(path)), dirname(dirname(dirname(path)))];
    for (const root of candidates) {
      for (const file of ['engine-component.json', 'BUILD.json', 'version.json', 'MANIFEST.json']) {
        try {
          const value = JSON.parse(readFileSync(join(root, file), 'utf8').replace(/^\uFEFF/, ''));
          const found = value.version || value.engineVersion || value.tag_name || value.build;
          if (typeof found === 'string' && (/^(?:v?\d+\.\d+\.\d+|b\d+)$/i.test(found) || /^v?\d+\.\d+\.\d+/.test(found))) return found.replace(/^v/, '');
        } catch {}
      }
    }
    const text = candidates.join('\\');
    const managed = text.match(/(?:^|[\\/])(v?\d+\.\d+\.\d+(?:-(?:ada|poly)\.\d+)?|b\d+)-[a-f\d]{8}(?:[\\/]|$)/i);
    if (managed) return managed[1];
    return text.match(/(?:^|[\\/])v(\d+\.\d+\.\d+)(?:[-\\/]|$)/i)?.[1]
      || text.match(/(?:^|[\\/])(b\d+)(?:[-\\/]|$)/i)?.[1]
      || null;
  }
  // Some bundled programs have no manifest. Probe only during an explicit
  // update check, never on each status refresh or while rendering the list.
  const fingerprint = path => {
    try { const s = statSync(path); return path + ':' + s.size + ':' + s.mtimeMs; } catch { return ''; }
  };
  async function localVersion(row) {
    const id = row.id, path = row.config.executable;
    if (!path || !row.installed || !['llama.cpp', 'basalt', 'ollama'].includes(id)) return row.version;
    if (id === 'llama.cpp' ? /^b\d+$/i.test(row.version) : compareEngineVersions(row.version, row.version) === 0) return row.version;
    const key = fingerprint(path);
    if (!key) return null;
    if (!probes.has(key)) probes.set(key, (async () => {
      try {
        const result = await runExecutable(path, ['--version'], { cwd: dirname(path), windowsHide: true, timeout: 8000, maxBuffer: 65536 });
        const text = [result.stdout, result.stderr].join('\n');
        const build = /(?:\bbuild\s+|^version:\s*)([1-9]\d*)(?=[,\s)]|$)/im.exec(text)?.[1];
        const version = id === 'llama.cpp' ? (build ? 'b' + build : null)
          : /(?:^|\s)v?(\d+\.\d+\.\d+(?:-[\w.-]+)?)(?=\s|$)/m.exec(text)?.[1];
        if (version && fingerprint(path) === key) versions.set(key, version);
        return version || null;
      } catch { return null; }
    })().finally(() => probes.delete(key)));
    return probes.get(key);
  }
  function state() {
    let manifest = {}; try { manifest = JSON.parse(readFileSync(join(bundledRoot, 'manifest.json'), 'utf8')).engines || {}; } catch {}
    return { defaultEngine: saved.defaultEngine, engines: ENGINE_DEFINITIONS.map(def => {
      const path = executable(def.id), { apiKey, ...c } = config(def.id);
      const bundled = !!path && resolve(path).toLowerCase().startsWith(resolve(bundledRoot).toLowerCase() + sep);
      const item = manifest[def.id], auxiliary = item?.sourceArchive && existsSync(join(bundledRoot, item.sourceArchive)) || item?.cli && existsSync(join(bundledRoot, item.cli));
      const backends = def.backends ?? ({
        ktransformers: ['CUDA', 'CPU/GPU 异构', '服务 API'], sglang: ['CUDA', '前缀缓存', '服务 API'], exllamav3: ['CUDA', 'EXL3', '服务 API'],
        lmdeploy: ['CUDA', 'TurboMind', 'PyTorch', '服务 API'], radiance: ['AMD HIP', 'Windows Brilliance'], powerinfer: ['CUDA', 'CPU 稀疏推理'],
        warp: ['CPU', 'Vulkan', '磁盘专家缓存'], zwaan: ['Linux/WSL 服务', 'CPU/GPU 分层'], cheetah: ['CUDA', 'Vulkan', 'CPU/GPU 分层']
      }[def.id] ?? ['服务 API']);
      const service = def.service ? serviceStatus.get(def.id) || { state: 'unchecked', message: '尚未检测，需要先部署并启动服务。' } : null;
      const hardwareIssue = engineHardwareIssue(def, hardwareProbe());
      const compatibility = hardwareIssue || (service ? (service.state === 'ready' ? '服务已响应，接口兼容' : '等待外部服务检测') : path ? `Windows 包已适配${def.id === 'llama.cpp' ? ` · 当前后端 ${selectedBackend()}` : ''}` : '等待安装 Windows 包');
      return { ...def, kvCapability: kvCapability(def.id), hardwareIssue, installable: !def.service || !!def.installableService, backends, backend: def.id === 'llama.cpp' ? selectedBackend() : null, compatibility, ...(auxiliary ? { packageStatus: item.kind, notice: item.notice } : {}), ...(service ? { serviceStatus: service } : {}), config: { ...c, hasApiKey: !!apiKey, executable: path || c.executable || '' }, installed: !!(path || (def.service && service?.state === 'ready')), bundled, version: path && (readComponentVersion(path) || (path === adaptive?.path ? adaptive.version : null) || (versions.size && versions.get(fingerprint(path))) || (c.executable === path ? c.version : null) || discoveredVersion(path) || (bundled ? readBundledVersion(def.id) : null)), update: reports.get(def.id) ?? null, job: [...jobs.values()].filter(j => j.engine === def.id).at(-1) ?? null };
    }) };
  }
  function readComponentVersion(path) { try { return JSON.parse(readFileSync(join(dirname(path),'engine-component.json'),'utf8')).version || null; } catch { return null; } }
  function readBundledVersion(id) { try { return JSON.parse(readFileSync(join(bundledRoot, 'manifest.json'), 'utf8')).engines[id]?.version ?? null; } catch { return null; } }
  async function releases(id, signal) {
    const def = engineDefinition(id);
    const list = await releaseList(def.repo, { fetcher, signal });
    // llama.cpp publishes numbered bXXXX builds as GitHub prereleases. They are
    // the official Windows binaries, so excluding all prereleases made llama
    // appear to have no update even when a new build was available.
    const stable = list.filter(r => r && typeof r.tag_name === 'string' && !r.draft && Array.isArray(r.assets) && (!r.prerelease || (id === 'llama.cpp' && /^b\d+$/.test(r.tag_name))));
    if (id === 'strata') {
      // App releases may contain only a different shape. Compare the engine
      // version in the signed-off package name, never the desktop tag.
      const candidates = [];
      for (const release of stable) {
        try {
          const asset = assetFor(id, release);
          const version = releaseVersion(id, release, asset);
          if (compareEngineVersions(version, version) === 0) candidates.push({ release, version });
        } catch { /* no verified Windows build of this shape here */ }
      }
      return candidates.sort((a,b) => compareEngineVersions(b.version, a.version))[0]?.release ?? stable[0];
    }
    const eligible = stable.filter(r => {
      if (id === 'llama.cpp') return /^b\d+$/.test(r.tag_name);
      if (id === 'basalt') return /^v?\d+\.\d+\.\d+(?:\+[\w.-]+)?$/.test(r.tag_name);
      if (id === 'magnitude' && r.tag_name.includes('@')) return r.tag_name.startsWith('@magnitudedev/cli@');
      return true;
    });
    const ranked = eligible.filter(r => compareEngineVersions(r.tag_name, r.tag_name) === 0)
      .sort((a, b) => compareEngineVersions(b.tag_name, a.tag_name));
    if (id === 'llama.cpp') {
      // GitHub exposes a build as its files arrive. A runtime-only upload
      // must not hide the newest complete build for this backend.
      for (const release of ranked) {
        try { assetFor(id, release); return release; } catch { /* incomplete */ }
      }
    }
    return ranked[0] ?? eligible[0];
  }
  function assetFor(id, release) {
    const assets = Array.isArray(release?.assets) ? release.assets : [];
    const patterns = { 'llama.cpp': /-bin-win-cpu-x64\.zip$/, ollama: /^ollama-windows-amd64\.zip$/, koboldcpp: /^koboldcpp\.exe$/i, strata: /^strata-engine-.*-windows-x86_64-(?:cuda-cuda13|cuda-cuda12|hip|sycl)\.tar\.gz$/, radiance: /^Brilliance-.*-win64\.zip$/i };
    if (id === 'strata' && config(id).variant === 'q4_lite') patterns[id] = /^strata-q4-lite-.*-windows-x86_64-(?:cuda-cuda13|cuda-cuda12|hip|sycl)\.tar\.gz$/;
    if (id === 'llama.cpp') patterns[id] = { cpu: /^llama-b\d+-bin-win-cpu-x64\.zip$/, cuda12: /^llama-b\d+-bin-win-cuda-12\.\d+-x64\.zip$/, cuda13: /^llama-b\d+-bin-win-cuda-13\.\d+-x64\.zip$/, vulkan: /^llama-b\d+-bin-win-vulkan-x64\.zip$/ }[selectedBackend()];
    const matcher = engineDefinition(id).assetPattern ? new RegExp(engineDefinition(id).assetPattern) : patterns[id];
    const matches = assets.filter(a => matcher instanceof RegExp && matcher.test(a?.name)
      && /^sha256:[a-f0-9]{64}$/i.test(a.digest || '') && Number.isSafeInteger(a.size) && a.size > 0
      && !/[\\/]/.test(a.name)
      && a.browser_download_url?.startsWith(`https://github.com/${engineDefinition(id).repo}/releases/download/`));
    const cards = id === 'strata' ? hardwareProbe().map(c => [c.vendor,c.name,c.backend].join(' ')).join(' ') : '';
    const priority = id !== 'strata' ? [] : /nvidia|cuda/i.test(cards) ? ['cuda-cuda13', 'cuda-cuda12']
      : /radeon|amd|hip/i.test(cards) ? ['hip'] : /intel|sycl/i.test(cards) ? ['sycl'] : ['cuda-cuda13','cuda-cuda12','hip','sycl'];
    if (priority.length && matches.length && !matches.some(a => priority.some(p => a.name.endsWith(p + '.tar.gz'))))
      throw new Error('此版本没有适配当前显卡的 Strata Windows 包。');
    const asset = priority.length
      ? matches.filter(a => priority.some(p => a.name.endsWith(p + '.tar.gz'))).sort((a, b) => priority.findIndex(p => a.name.includes(p)) - priority.findIndex(p => b.name.includes(p))
        || compareEngineVersions(releaseVersion(id, release, b), releaseVersion(id, release, a)))[0]
      : matches[0] ?? (id === 'koboldcpp' ? assets.find(a => a.name === 'koboldcpp.exe') : null);
    if (!asset || !/^sha256:[a-f0-9]{64}$/i.test(asset.digest || '') || !asset.browser_download_url?.startsWith(`https://github.com/${engineDefinition(id).repo}/releases/download/`) || !Number.isSafeInteger(asset.size) || asset.size < 1) throw new Error('此引擎版本缺少对应 Windows 包或官方 SHA-256。');
    if (id === 'llama.cpp') {
      if (!asset.name.startsWith('llama-' + release.tag_name + '-'))
        throw new Error('安装包构建号与发布版本不一致。');
      const suffix = /-bin-win-(cuda-\d+\.\d+-x64)\.zip$/.exec(asset.name)?.[1];
      if (suffix) {
        const name = 'cudart-llama-bin-win-' + suffix + '.zip';
        const url = 'https://github.com/' + engineDefinition(id).repo + '/releases/download/' + release.tag_name + '/' + name;
        const runtime = assets.find(a => a?.name === name && a.browser_download_url === url
          && /^sha256:[a-f0-9]{64}$/i.test(a.digest || '') && Number.isSafeInteger(a.size) && a.size > 0);
        if (!runtime) throw new Error('CUDA 更新包缺少匹配的官方运行库或校验信息，已保留原引擎。');
        return { ...asset, sha256: asset.digest.slice(7), runtime: { ...runtime, sha256: runtime.digest.slice(7) } };
      }
    }
    return { ...asset, sha256: asset.digest.slice(7) };
  }
  const releaseVersion = (id, release, asset) => id === 'strata' ? /^strata-(?:engine|q4-lite)-(.+?)-windows-/.exec(asset.name)?.[1] || release.tag_name : release.tag_name;
  const selected = id => id === 'strata' ? (config(id).variant || 'standard') : id === 'llama.cpp' ? selectedBackend() : id;
  const currentRow = id => state().engines.find(e => e.id === id);
  async function candidate(id, row, signal) {
    const selection = selected(id);
    const [release, current] = await Promise.all([releases(id, signal), localVersion(row)]);
    signal?.throwIfAborted();
    if (!release) {
      if (id === 'powerinfer') throw new Error('PowerInfer 暂无官方 Windows 发布版本，已跳过下载。');
      throw new Error('尚未发布可用版本。');
    }
    if (selection !== selected(id) || (executable(id) || '') !== (row.installed ? row.config.executable || '' : ''))
      throw new Error('引擎规格或路径已改变，请重新检查。');
    const component = id === 'strata' ? assetFor(id, release) : null;
    const version = releaseVersion(id, release, component);
    const report = updateDecision(row.installed, current, version);
    if (!report.available) return { report };
    const asset = component || (id === 'basalt' ? engineAsset(release) : assetFor(id, release));
    return { report: { ...report, assetName: asset.name, downloadUrl: 'https://gh-proxy.com/' + asset.browser_download_url,
      message: '下载通过国内加速链接，安装前校验官方 SHA-256。' }, release, asset };
  }
  async function check(id, row = currentRow(id)) {
    const def = engineDefinition(id), token = Symbol(id);
    checks.set(id, token);
    const external = (def.service && !def.installableService) || def.installation === 'source';
    let result;
    try {
      if (external) {
        const release = await releases(id);
        result = { version: release?.tag_name || null, available: false, comparisonKnown: false, managedExternally: true,
          message: release ? '此引擎在独立环境中维护，请在部署环境更新版本。' : '仓库尚无正式发布版本，请在部署环境维护。' };
      } else result = (await candidate(id, row)).report;
    } catch (error) { result = { ...(external ? { managedExternally: true } : {}), available: false, error: describeEngineError(error) }; }
    if (checks.get(id) !== token || batchClosed) return { available: false, message: '原检查已失效。' };
    reports.set(id, result);
    changed();
    return result;
  }
  async function checkAll() {
    const rows = state().engines;
    const engines = await Promise.all(rows.map(async e => ({ id: e.id, name: e.name, installed: e.installed, ...(await check(e.id, e)) })));
    return { checkedAt: new Date().toISOString(), engines };
  }
  function activate(id, result) {
    const old = saved.configs[id];
    saved.configs[id] = { ...old, executable: result.executable, version: result.version };
    try { persist(); } catch (error) { saved.configs[id] = old; throw error; }
  }
  function install(id, { batch = false, onProgress, signal, complete } = {}) {
    const definition = engineDefinition(id);
    if (definition.service && !definition.installableService) throw new Error(definition.unavailableReason || '此引擎需要在独立环境部署，请先连接服务。');
    if (batchClosed || (batchRunning && !batch) || [...jobs.values()].some(j => j.state === 'running')) throw new Error('请等待当前引擎下载完成。');
    const previous = currentRow(id);
    checks.delete(id);
    if (batch && !previous.installed) throw new Error('未安装该引擎，已跳过自动更新。');
    const abort = new AbortController(), job = { id: randomUUID(), engine: id, state: 'running', percent: 0, message: '正在检查版本…' }; jobs.set(job.id, job); aborts.set(job.id, abort);
    const cancel = () => abort.abort();
    if (signal?.aborted) cancel();
    signal?.addEventListener('abort', cancel, { once: true });
    const progress = value => { onProgress?.(value); job.message = value.summary || '正在通过国内加速下载…'; if (value.total) job.percent = Math.round(value.downloaded / value.total * 100); changed(); };
    void (async () => {
      abort.signal.throwIfAborted();
      if (definition.installation === 'source') {
        if (previous.installed) {
          job.skipped = true; job.message = '此引擎由源码构建，无法确认有新版，未重复安装。'; return;
        }
        const result = await installSourceEngine(definition, { directory, signal: abort.signal, progress, runExecutable, baseExecutable: executable('basalt') });
        abort.signal.throwIfAborted();
        activate(id, result); return;
      }
      const { release, asset, report } = await candidate(id, previous, abort.signal);
      const { version } = report;
      reports.set(id, report);
      if (!report.available) {
        job.skipped = true;
        job.message = report.message;
        return;
      }
      if (isBasaltFamily(id)) {
        const result = await installBasalt({ enginesDirectory: join(directory, 'packages', id), repo: definition.repo,
          selectedRelease: release, installedVersion: report.current, previousExecutable: executable(id), dependencyExecutable: executable('basalt'),
          fetcher, runExecutable, extractArchive, signal: abort.signal, onProgress: progress });
        abort.signal.throwIfAborted();
        if (result.current) { job.skipped = true; job.message = result.message; return; }
        activate(id, result); return;
      }
      const parent = join(directory, 'packages', id === 'strata' && config(id).variant === 'q4_lite' ? 'strata-q4-lite' : id, ...(id === 'llama.cpp' ? [selectedBackend()] : [])), target = join(parent, `${String(release.tag_name).replace(/[^A-Za-z0-9._-]/g, '_').slice(0, 100)}-${randomUUID().slice(0, 8)}`), archive = join(directory, asset.name + '.part-' + randomUUID());
      await mkdir(parent, { recursive: true });
      try {
        await downloadVerified(asset, archive, { fetcher, signal: abort.signal, resume: true, downloadEngine: fetcher === fetch ? getDownloadEngine() : null, onProgress: progress }); job.message = '校验通过，正在安装…'; changed();
        if (asset.name.endsWith('.zip')) await extractArchive(archive, target, abort.signal);
        else if (asset.name.endsWith('.exe')) { await mkdir(target); await copyFile(archive, join(target, engineDefinition(id).program)); }
        else {
          const listing = await runExecutable('tar.exe', ['-tzf', archive], { windowsHide: true, timeout: 60000, maxBuffer: 8 * 1024 ** 2 });
          if (listing.stdout.split(/\r?\n/).some(p => /(^[/\\]|^[A-Za-z]:|(^|[/\\])\.\.([/\\]|$))/.test(p))) throw new Error('引擎压缩包包含不安全路径。');
          const verbose = await runExecutable('tar.exe', ['-tvzf', archive], { windowsHide: true, timeout: 60000, maxBuffer: 8 * 1024 ** 2 });
          if (verbose.stdout.split(/\r?\n/).some(p => p && !/^[-d]/.test(p))) throw new Error('引擎包包含链接或不支持的条目。');
          await mkdir(target); await runExecutable('tar.exe', ['-xzf', archive, '-C', target], { windowsHide: true, timeout: 300000 });
        }
        let program = findProgram(target, id === 'strata' && config(id).variant === 'q4_lite' ? ['strata.exe', 'strata-q4-lite.exe'] : [engineDefinition(id).program]); if (!program) throw new Error('引擎安装包中未找到启动程序。');
        if (asset.runtime) {
          const runtimeArchive = archive + '-cudart';
          try { await downloadVerified(asset.runtime, runtimeArchive, { fetcher, signal: abort.signal, resume: true, downloadEngine: fetcher === fetch ? getDownloadEngine() : null, onProgress: progress }); await extractArchive(runtimeArchive, target, abort.signal); } finally { await rm(runtimeArchive, { force: true }).catch(() => {}); }
        }
        await prepareOptionalEngine(definition, target, program, { signal: abort.signal, progress, fetcher, runExecutable, release });
        job.message = '正在验证新引擎支持当前加载参数…'; changed();
        await verifyEngineOptions(id, program, config(id), runExecutable);
        if (id === 'strata') {
          const component = JSON.parse(readFileSync(join(dirname(program), 'engine-component.json'), 'utf8').replace(/^\uFEFF/, ''));
          if (component.id !== (config(id).variant === 'q4_lite' ? 'strata-q4-lite' : 'strata-engine')
              || compareEngineVersions(component.version, version) !== 0)
            throw new Error('Strata 组件规格或版本与下载清单不符，已保留原引擎。');
        }
        abort.signal.throwIfAborted();
        activate(id, { executable: program, version });
      } catch (error) { await rm(target, { recursive: true, force: true }).catch(() => {}); throw error; }
      finally { await rm(archive, { force: true }).catch(() => {}); }
    })().then(() => {
      checks.delete(id);
      job.state = 'done'; job.percent = 100;
      if (job.skipped) return;
      const version = saved.configs[id].version;
      job.message = '安装完成，已保留模型与引擎参数，下次加载使用新版本。';
      reports.set(id, { version, current: version, available: false, comparisonKnown: true, message: job.message });
    }).catch(error => { job.state = abort.signal.aborted ? 'cancelled' : 'error'; job.message = error.message; }).finally(() => {
      signal?.removeEventListener('abort', cancel);
      aborts.delete(job.id);
      complete?.({ ...job });
      changed();
    });
    return { ...job };
  }
  let batchRunning=false,batchClosed=false;
  function recordServiceStatus(id,ready,message) {serviceStatus.set(id,{state:ready?'ready':'offline',message,checkedAt:new Date().toISOString()});changed();}
  async function probeService(id) {
    const def=engineDefinition(id);if(!def.service)throw new Error('此引擎由客户端直接启动。');
    try{const models=await discoverServiceModels(config(id),{fetcher});recordServiceStatus(id,true,`服务已响应，发现 ${models.length} 个模型。`);return models;}
    catch(error){recordServiceStatus(id,false,'服务未启动或无法访问。');throw error;}
  }
  function installAll(installComfy = null) {
    if (batchRunning || [...jobs.values()].some(j => j.state === 'running')) throw new Error('引擎更新正在进行。');
    const queue = state().engines.filter(e => e.installed && e.installable && e.update?.available).map(e => e.id);
    if (installComfy) queue.push('comfyui');
    if (!queue.length) return { ok: true, engines: [] };
    batchRunning = true;
    void (async () => {
      for (const id of queue) {
        if (batchClosed) break;
        try {
          if (id === 'comfyui') installComfy();
          else if (reports.get(id)?.available) await new Promise(complete => install(id, { batch: true, complete }));
        }
        catch (error) { reports.set(id, { error: error.message }); changed(); }
      }
    })().finally(() => { batchRunning = false; changed(); });
    return { ok: true, engines: queue };
  }
  async function checkAndInstallAll() {
    const checked = await checkAll();
    return { ...installAll(), checkedAt: checked.checkedAt, checked: checked.engines };
  }
  async function updateBasalt({ signal, onProgress }) {
    const job = await new Promise(complete => install('basalt', { complete, signal, onProgress }));
    if (job.state !== 'done') throw new Error(job.message);
    return { current: !!job.skipped, version: currentRow('basalt').version, executable: executable('basalt'),
      message: job.message, restartRequired: !job.skipped };
  }
  return { state, config, executable, check, updateBasalt, checkAll, checkAndInstallAll, install, installAll, probeService, recordServiceStatus, setDefault(id) { engineDefinition(id); saved.defaultEngine = id; persist(); return state(); }, save(id, input) {
    if ([...jobs.values()].some(j => j.engine === id && j.state === 'running')) throw new Error('此引擎正在更新，请稍后再保存。');
    if (input.previousExecutable !== undefined && input.previousExecutable !== (executable(id) || ''))
      throw new Error('引擎文件已更新，请重新打开设置。');
    const next = validateEngineConfig(input, engineDefinition(id)), old = config(id);
    if (input.previousExecutable !== undefined) delete next.version;
    const slot = c => id === 'strata' ? c.variant || 'standard' : id === 'llama.cpp' ? selectedBackend(c.backend || 'auto') : '';
    const changedSlot = slot(old) !== slot({ ...old, ...next });
    if (id === 'llama.cpp' && !changedSlot && next.backend && next.backend !== old.backend && !next.executable) {
      next.executable = old.executable;
      next.version = old.version;
    }
    if (changedSlot) {
      const slots = ((saved.selections ??= {})[id] ??= {});
      if (old.executable) slots[slot(old)] = { executable: old.executable, version: old.version };
      const selected = slots[slot({ ...old, ...next })];
      if (!next.executable || next.executable === old.executable || next.executable === executable(id)) {
        next.executable = selected?.executable && existsSync(selected.executable) ? selected.executable : '';
        next.version = next.executable ? selected.version : undefined;
      }
      for (const [key, job] of jobs) if (job.engine === id) jobs.delete(key);
    }
    if (next.executable !== undefined && next.executable !== old.executable && next.version === undefined) {
      next.version = next.executable && next.executable === executable(id) ? old.version : undefined;
    }
    saved.configs[id] = { ...saved.configs[id], ...next };
    checks.delete(id); reports.delete(id); serviceStatus.delete(id); persist(); return state();
  }, cancel(id) { aborts.get(id)?.abort(); return state(); }, close() { batchClosed=true;for (const a of aborts.values()) a.abort(); }, directory };
}

function radianceScript(program) {
  if (!program) return null;
  for (const root of [dirname(program), dirname(dirname(program))]) { const script = join(root, 'serve.ps1'); if (existsSync(script)) return script; }
  return null;
}
export function radianceLauncher(model, options, program, cards = []) {
  const script = radianceScript(program);
  if (!script) throw new Error('Radiance Windows 运行包不完整，缺少 serve.ps1。');
  const cpu = options.gpuLayers === 0 || !cards.some(card => /amd|radeon/i.test(`${card.vendor || ''} ${card.name || ''}`));
  return { executable: process.env.BASALT_POWERSHELL || 'powershell.exe', cwd: dirname(script), args: ['-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File', script, '-Model', model.path, '-Listen', '127.0.0.1', '-Port', String(options.port), '-ApiKey', 'off', '-NoPrompt', ...(cpu ? ['-Cpu'] : [])], env: { BRILLIANCE_NO_UPDATE_CHECK: '1', BRILLIANCE_HF_CACHE: join(APP_ROOT, 'work', 'radiance-cache') } };
}
export function powerInferLauncher(model, options, program) {
  return {executable:process.execPath,cwd:dirname(program),args:[fileURLToPath(new URL('./basalt-powerinfer.mjs',import.meta.url)),'--engine',program,'--model',model.path,'--alias',model.alias,'--context',String(options.context??model.max_context),'--threads',String(options.threads||4),'--parallel',String(Math.max(1,Math.min(6,Number(options.parallel??model.max_running)||1))),'--port',String(options.port)],env:{}};
}

export function strataLauncher(model, options, directory, engineExecutable) {
  const root = join(APP_ROOT, 'engines', 'strata', 'control'), python = join(root, 'python', 'python.exe');
  if (!existsSync(python)) throw new Error('Strata Control 运行组件缺失，请重新安装客户端。');
  if (model.strataConfig?.path) return preparedStrataLauncher(model, options, directory, engineExecutable, {root, python});
  let components = join(APP_ROOT, 'engines', 'strata', 'components');
  if (engineExecutable && !resolve(engineExecutable).startsWith(resolve(components))) {
    // Expose the selected package through the directory layout expected by the unchanged upstream launcher.
    const manifest = join(dirname(engineExecutable), 'engine-component.json');
    if (!existsSync(manifest)) throw new Error('Strata 引擎目录缺少 engine-component.json，请选择完整官方引擎包。');
    components = join(directory, 'strata-components');
    const engineRoot = join(components, 'engine'); mkdirSync(engineRoot, { recursive: true });
    const link = join(engineRoot, 'selected-' + createHash('sha256').update(engineExecutable).digest('hex').slice(0, 12));
    // A junction points only to the explicitly selected engine directory and avoids copying CUDA libraries.
    if (!existsSync(link)) symlinkSync(dirname(engineExecutable), link, 'junction');
  }
  const overrides = strataOptionOverrides(model, options);
  return { executable: python, cwd: root, args: [join(root, 'strata.py'), 'launch', '--model-path', model.path, '--custom-label', model.alias, '--context', String(options.context ?? model.max_context), '--vision', options.vision === 'yes' ? 'on' : 'off', '--port', String(options.port), '--listen', '127.0.0.1', '--parallel', String(options.parallel ?? 1), '--tune', 'skip', '--no-tui', '--no-api-key', '--yes', '--output', 'json', '--data-dir', join(directory, 'strata-model-data'), ...overrides],
    env: { STRATA_HOME: join(directory, 'strata-profile'), STRATA_DATA_DIR: join(directory, 'strata-model-data'), STRATA_RUNTIME_DIR: join(directory, 'strata-runtime'), STRATA_SETTINGS_FILE: join(directory, 'strata-app-settings.json'), STRATA_COMPONENTS_DIR: components, STRATA_CONTROL_DIR: root, STRATA_NO_ACQUIRE: '1', PYTHONNOUSERSITE: '1', PYTHONUTF8: '1', PYTHONUNBUFFERED: '1' } };
}

export function strataOptionOverrides(model, options) {
  const choices = { ...model.engineOptions?.strata, ...options }, args = [];
  for (const [key, flag] of Object.entries({ spec: 'spec', prefill: 'prefill', vramReserve: 'vram-reserve-mib', ramKeep: 'ram-keep-gib', pleRowCache: 'ple-row-cache', pleInflight: 'ple-inflight', pleIo: 'ple-io', kvResident: 'kv-resident' })) {
    if (choices[key] !== undefined) args.push('--set', `${flag}=${choices[key]}`);
  }
  if (choices.kv) args.push('--kv', choices.kv);
  if (choices.drafting) args.push('--drafting', choices.drafting);
  return args;
}

export function preparedStrataLauncher(model, options, directory, engineExecutable, runtime = {}) {
  const root = runtime.root || join(APP_ROOT, 'engines', 'strata', 'control'), python = runtime.python || join(root, 'python', 'python.exe');
  const source = JSON.parse(readFileSync(model.strataConfig.path, 'utf8').replace(/^\uFEFF/, ''));
  if (!Array.isArray(source.args) || !source.tokenizer || !existsSync(source.tokenizer)) throw new Error('已准备的 Strata 配置不完整，缺少参数或分词器。');
  const variant = model.strataConfig.variant;
  if (variant === 'q4_lite') {
    const roots = [join(dirname(dirname(engineExecutable || '')), 'q4_lite'), join(process.env.LOCALAPPDATA || '', 'Strata', 'components', 'shapes', 'q4_lite', 'engine')];
    let selectedId; try { selectedId = JSON.parse(readFileSync(join(dirname(engineExecutable), 'engine-component.json'), 'utf8')).id; } catch {}
    if (selectedId !== 'strata-q4-lite') {
      const names = /\/strata-q4-lite$/.test(source.exe || '') ? ['strata-q4-lite.exe'] : ['strata.exe'];
      const found = roots.map(r => findProgram(r, names)).find(Boolean);
      if (found) engineExecutable = found;
      else throw new Error('此已准备模型需要 Strata 的 Qwen4 专用引擎。请在引擎设置选择 Qwen4 专用更新包并安装，或选择本机 strata-q4-lite.exe。');
    }
    if (model.format === 'gguf' && /strata-q4-lite\.exe$/i.test(engineExecutable || '') && existsSync(join(dirname(engineExecutable), 'strata.exe'))) engineExecutable = join(dirname(engineExecutable), 'strata.exe');
  }
  if (!engineExecutable || !existsSync(engineExecutable)) throw new Error('已准备模型需要的 Strata 引擎不存在。');
  const config = { ...source, exe: engineExecutable, cwd: existsSync(source.cwd || '') ? source.cwd : root, host: '127.0.0.1', port: options.port, api_key: '', open_browser: false, model_name: model.alias, parallel: options.parallel || 1, log: join(directory, 'engine.log'), lib_dirs: [...new Set([dirname(engineExecutable), ...(source.lib_dirs || [])])] };
  const args = source.args.slice();
  function flag(name, value) { for (let at; (at = args.indexOf(name)) >= 0;) args.splice(at, at + 1 < args.length && !args[at + 1].startsWith('--') ? 2 : 1); if (value !== undefined && value !== null && value !== '') args.push(name, String(value)); }
  flag('--max-context', options.context ?? model.max_context);
  const choices = { ...model.engineOptions?.strata, ...options };
  for (const [key, name] of Object.entries({spec:'--spec',prefill:'--prefill',vramReserve:'--vram-reserve-mib',ramKeep:'--ram-keep-gib',pleRowCache:'--ple-row-cache',pleInflight:'--ple-inflight',pleIo:'--ple-io',kv:'--kv',kvResident:'--kv-resident'})) if (choices[key] !== undefined) flag(name, choices[key]);
  if (model.companions?.ple) flag('--ple-gguf', model.companions.ple);
  if (choices.drafting) { config.drafting = choices.drafting; config.mtp = choices.drafting !== 'off'; if (choices.drafting === 'off') { flag('--spec', 0); flag('--mtp', null); delete config.qwen4_mtp; } }
  if (options.vision !== 'yes') { delete config.vision; flag('--vision', null); config.ui_vision_enabled = false; }
  else if (model.companions?.mmproj) { const visual = { ...(source.vision || {}), mmproj: model.companions.mmproj }; const localVision = join(dirname(engineExecutable), 'strata-vision.exe'); if (existsSync(localVision)) visual.exe = localVision; config.vision = visual; flag('--vision', model.companions.mmproj); }
  config.args = args; config.args_written = args.slice();
  // Control re-applies captured user_args after args. Keep the private launch copy
  // consistent so stale context/vision/tuning flags cannot override the UI choice.
  config.user_args = args.slice();
  mkdirSync(directory, { recursive: true }); const file = join(directory, 'prepared-run.json'); writeFileSync(file, JSON.stringify(config, null, 2));
  return { mode: 'direct', executable: python, cwd: root, args: ['-m', 'serve.server', '--engine', 'strata', '--config', file, '--host', '127.0.0.1', '--port', String(options.port), '--parallel', String(options.parallel || 1)], env: { PYTHONNOUSERSITE: '1', PYTHONUTF8: '1', PYTHONUNBUFFERED: '1', STRATA_HOME: join(directory, 'profile'), STRATA_RUNTIME_DIR: join(directory, 'runtime') } };
}

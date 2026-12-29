import { currentRoute } from './strata-models.mjs';

const lookup = 'basalt_find_tools';
const service = name => /^mcp__([^_].*?)__/.exec(name)?.[1];
const maxSelected = 16;
const pageSize = 6;

// Only the visible schemas of a large server are indexed. The model still calls
// the original tools, through the same scope, approval and argument validation.
export function installToolIndex(ctx) {
  const indexes = new WeakMap();
  const wrapped = new WeakSet();
  // On this Harness, timeoutMs for a job-backed command is a foreground
  // wait, not a process deadline. Return the tracked job id promptly so the
  // assistant can continue. Preserve an explicitly requested wait. Do not shorten a kill timeout or detach commands
  // on backends without job tracking.
  function boundForegroundWait(agent, schemas) {
    if (!schemas.some(t => t.name === 'job_output') || !schemas.some(t => t.name === 'job_kill')) return;
    for (const t of schemas) {
      if (t.name !== 'pwsh' && t.name !== 'bash') continue;
      const props = t.parameters?.properties;
      if (!props?.run_in_background || !/moves to the background as a job/i.test(props.timeoutMs?.description ?? '')) continue;
      const tool = ctx.tools.get(t.name, agent);
      if (!tool || wrapped.has(tool) || typeof tool.execute !== 'function' || Object.isFrozen(tool)) continue;
      const execute = tool.execute;
      tool.execute = function(args, exec) {
        if (!args || args.run_in_background || !exec?.agent ||
            !/^strata-local(?:$|[-~])/.test(currentRoute(exec.agent)?.provider ?? '') ||
            !ctx.tools.get('job_output', exec.agent) || !ctx.tools.get('job_kill', exec.agent))
          return execute.call(this, args, exec);
        const wait = args.timeoutMs;
        return execute.call(this, wait == null
          ? { ...args, timeoutMs: 30000 } : args, exec);
      };
      wrapped.add(tool);
    }
  }
  ctx.tools.register({
    name: lookup,
    description: 'Find additional tools by name or keywords. Matching tools become directly callable next step.',
    parameters: { type: 'object', properties: {
      query: { type: 'string', description: 'Tool name, service, keywords, or * to browse.' },
      offset: { type: 'integer', minimum: 0 },
    }, required: ['query'], additionalProperties: false },
    output: { schema: { type: 'string' }, render: (_, text) => [{ type: 'text', text }] },
    async execute(args, { agent }) {
      const index = indexes.get(agent.session);
      if (!index || !args || typeof args.query !== 'string') return 'No matching tools.';
      const query = args.query.toLowerCase().trim().slice(0, 256);
      const terms = query.split(/[\s_.:,/\-]+/).filter(Boolean).slice(0, 10);
      const hits = [];
      for (const tool of index.tools) {
        const name = tool.name.toLowerCase(), description = String(tool.description || '').toLowerCase();
        const score = name === query ? 1000 : query === '*' ? 1 :
          terms.reduce((n, t) => n + (name.includes(t) ? 10 : description.includes(t) ? 1 : 0), 0);
        if (score && ctx.tools.get(tool.name, agent)) hits.push({ tool, score });
      }
      const start = Number.isSafeInteger(args.offset) ? Math.max(0, args.offset) : 0;
      const page = hits.sort((a, b) => b.score - a.score).slice(start, start + pageSize);
      for (const { tool } of page) {
        index.names.delete(tool.name);
        index.names.add(tool.name);
        if (index.names.size > maxSelected) index.names.delete(index.names.values().next().value);
      }
      return JSON.stringify({ total: hits.length, next: start + page.length < hits.length ? start + page.length : null,
        tools: page.map(({ tool }) => ({ name: tool.name, description: tool.description?.slice(0, 140) })) });
    },
  });
  ctx.on('system-prompt/assemble', async (_assembly, { agent }, next) => {
    const assembly = await next();
    const all = assembly.tools;
    if (!all?.some(t => t.name === lookup)) return assembly;
    const original = all.filter(t => t.name !== lookup);
    const session = agent?.session;
    if (!session || !/^strata-local(?:$|[-~])/.test(currentRoute(agent)?.provider ?? ''))
      return { ...assembly, tools: original };
    boundForegroundWait(agent, original);
    const sizes = new Map();
    for (const tool of original) {
      const key = service(tool.name);
      if (key) sizes.set(key, (sizes.get(key) || 0) + JSON.stringify(tool).length);
    }
    const large = [...sizes.keys()].filter(key => sizes.get(key) > 48 * 1024);
    if (!large.length) {
      indexes.delete(session);
      return { ...assembly, tools: original };
    }
    const indexed = original.filter(t => large.includes(service(t.name)));
    const names = indexes.get(session)?.names ?? new Set();
    if (!indexes.has(session)) {
      const old = session.requestHeader?.()?.tools ?? [];
      if (old.some(t => t.name === lookup))
        for (const t of old) if (large.includes(service(t.name)) && names.size < maxSelected) names.add(t.name);
    }
    indexes.set(session, { names, tools: indexed });
    const tools = all.filter(t => !large.includes(service(t.name)) || names.has(t.name)).map(t => t.name === lookup
      ? { ...t, description: t.description + ' Available services: ' + large.join(', ') + '. Search before using these services.' } : t);
    return { ...assembly, tools };
  });
}

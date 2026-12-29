export interface ConversationSlot {
  id?: string | number;
  session_id?: string | null;
  conversation_id?: string | null;
  is_processing?: boolean;
  state?: string;
  ctx_used?: number;
  generated?: number;
  prefill_done?: number;
  prompt_tokens?: number;
  tok_s?: number;
}
export interface MonitoredChat {
  id: string;
  title: string;
  messages: { streaming?: boolean }[];
  archived?: boolean;
  showcase?: boolean;
}
export interface ConversationReading extends ConversationSlot {
  key: string;
  title: string;
  current: boolean;
}

/** Use this conversation's engine, not whichever model is the app default. */
export function conversationRuntime<T extends { status: string; metrics: Record<string, any> | null; context?: number }>(
  instances: T[], chats: MonitoredChat[], current: MonitoredChat | null,
): { instance: T; slot: ConversationReading; usedTokens: number | null; processing: boolean } | null {
  if (!current) return null;
  const ready = instances.filter(instance => instance.status === 'ready');
  const matches = ready.flatMap(instance => {
    const slots: ConversationSlot[] = Array.isArray(instance.metrics?.live?.slot_details) ? instance.metrics!.live.slot_details : [];
    // Anonymous telemetry is useful only when one engine and one chat are working.
    const scoped = ready.length === 1 ? slots : slots.filter(slot => slot.session_id || slot.conversation_id);
    const slot = conversationReadings(chats, current, scoped).find(row => row.current && row.id != null);
    if (!slot) return [];
    const nativeSlot = scoped.find(row => row.id === slot.id);
    // The row also marks a chat waiting for a slot as busy. Only native activity
    // makes its cached count fresher than the last completed request.
    const processing = nativeSlot?.is_processing === true || nativeSlot?.is_processing === undefined
      && ['reading', 'prefill', 'prompt', 'generating', 'thinking'].includes(nativeSlot?.state ?? '');
    const valid = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value) && value >= 0;
    const usedTokens = valid(slot.ctx_used) ? slot.ctx_used
      : processing && valid(slot.prefill_done) ? slot.prefill_done + (valid(slot.generated) ? slot.generated : 0) : null;
    return [{ instance, slot, usedTokens, processing }];
  });
  return matches.find(row => row.processing) ?? matches[0] ?? null;
}

/** Cache occupancy and request capacity are not conversation identities. */
export function conversationReadings(chats: MonitoredChat[], current: MonitoredChat | null, slots: ConversationSlot[]): ConversationReading[] {
  const known = new Map(chats.filter(c => !c.archived && !c.showcase).map(c => [c.id, c]));
  if (current && !current.showcase && !current.archived) known.set(current.id, current);
  const result = new Map<string, ConversationReading>();
  const add = (chat: MonitoredChat) => {
    if (!result.has(chat.id)) result.set(chat.id, {
      key: chat.id, title: chat.title, current: chat.id === current?.id,
      is_processing: chat.messages.some(m => m.streaming),
      state: chat.messages.some(m => m.streaming) ? 'waiting' : 'idle',
    });
  };
  // Store order is stable across selection and telemetry updates.
  for (const chat of known.values()) if (chat.id === current?.id || chat.messages.some(m => m.streaming)) add(chat);
  const anonymous: ConversationSlot[] = [];
  for (const slot of slots) {
    const identity = slot.session_id || slot.conversation_id;
    if (!identity) { if (slot.is_processing) anonymous.push(slot); continue; }
    const chat = known.get(identity);
    // Ignore warmups, title helpers, external requests and deleted chats.
    if (!chat) continue;
    add(chat);
    const row = result.get(identity)!;
    // A session may own several slots. Prefer its active request to old cache.
    if (row.id == null || slot.is_processing || !row.is_processing) {
      const busy = row.is_processing || slot.is_processing;
      Object.assign(row, slot, { is_processing: busy });
    }
  }
  // Old backends cannot identify slots. Associate only an unambiguous request;
  // never guess which of several chats owns the engine's aggregate progress.
  const working = [...result.values()].filter(r => r.is_processing);
  if (working.length === 1 && anonymous.length === 1 && working[0].id == null)
    Object.assign(working[0], anonymous[0]);
  return [...result.values()].sort((a, b) => [...known.keys()].indexOf(a.key) - [...known.keys()].indexOf(b.key));
}

export function conversationProgress(row: ConversationSlot): number | null {
  if (!row.is_processing || !['reading', 'prefill', 'prompt'].includes(row.state ?? '')) return null;
  const { prefill_done: done, prompt_tokens: total } = row;
  return typeof done === 'number' && Number.isFinite(done) && typeof total === 'number' && Number.isFinite(total) && total > 0
    ? Math.round(Math.min(1, Math.max(0, done / total)) * 100) : null;
}

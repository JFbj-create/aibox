import { useEffect, useRef, useState } from 'react';
import { tr } from '../lib/i18n';
import { activeStatusWords, formatTurnElapsed, isPlayful, useLiveStatus } from '../lib/live-status';
import { useNative } from '../lib/native';

/**
 * The line under the newest message while the model works: a live pulse, what stage/action it is doing now,
 * active generation speed, elapsed duration, and token count — plus an amber stall cue if engine & stream sit idle >45s.
 */
export function StatusLine({
  sessionId,
  startedAt,
  tokens,
  tps,
  stageTitle,
  completedStages,
  hasContent,
  hasReasoning,
}: {
  sessionId: string | null;
  startedAt: number;
  tokens?: number;
  tps?: number;
  stageTitle?: string | null;
  completedStages?: number;
  hasContent?: boolean;
  hasReasoning?: boolean;
}) {
  const frame = useLiveStatus(sessionId);
  const engineSnap = useNative(n => {
    const ready = n?.instances.filter(i => i.status === 'ready') ?? [];
    for (const inst of ready) {
      const live = inst.metrics?.live;
      const slots: { session_id?: string; state?: string; is_processing?: boolean; prefill_done?: number; prompt_tokens?: number; tok_s?: number }[] =
        Array.isArray(live?.slot_details) ? live.slot_details : [];
      const own = slots.find(s => s.is_processing && sessionId && s.session_id === sessionId);
      const single = ready.length === 1 && !(live?.running > 1) && !slots.some(s => s.is_processing && s.session_id);
      if (!own && !single) continue;
      const phase = own?.state ?? live?.state ?? inst.phase ?? 'idle';
      const reading = ['prompt', 'reading', 'prefill'].includes(phase);
      const speed = reading ? live?.prefill_tok_s_mean ?? live?.prompt_per_second : own?.tok_s ?? live?.tok_s ?? live?.tps ?? live?.predicted_per_second;
      const done = own?.prefill_done ?? (single ? live?.prompt_read : null);
      const total = own?.prompt_tokens ?? (single ? live?.prompt_total : null);
      const progress = reading && Number.isFinite(done) && total > 0 && done >= 0 && done <= total
        ? '预填充 ' + done.toLocaleString() + ' / ' + total.toLocaleString() + ' · ' + Math.floor(done * 100 / total) + '%' : '';
      return [phase, speed > 0 && (!own || !reading || live?.running === 1) ? Number(speed).toFixed(1) : '', progress].join('|');
    }
    return '';
  });
  const [enginePhase, engineSpeedRaw, progress] = engineSnap.split('|');
  const engineSpeed = engineSpeedRaw ? Number(engineSpeedRaw) : null;

  const [now, setNow] = useState(() => Date.now());
  const [rotation, setRotation] = useState(0);
  const lastActivityRef = useRef<number>(Date.now());
  const count = frame?.tokens ?? tokens;

  useEffect(() => {
    lastActivityRef.current = Date.now();
  }, [frame?.seq, frame?.receivedAt, count, tps, engineSnap]);

  useEffect(() => {
    if (!frame) return;
    const tick = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(tick);
  }, [!!frame]);

  const playful = !!frame && isPlayful(frame);
  useEffect(() => {
    if (!playful) return;
    const spin = setInterval(() => setRotation(r => r + 1), 3500);
    return () => clearInterval(spin);
  }, [playful]);

  if (!frame) return null;

  const silentSec = Math.floor(Math.max(0, now - lastActivityRef.current) / 1000);
  const stalled = frame.phase === 'waiting' && frame.code !== 'local-queued' && (!enginePhase || enginePhase === 'idle') && silentSec >= 45;
  const streamRate = frame.code === 'local-prefill' ? Number(frame.args?.prefillRate) : 0;
  const shownTps: number | null = streamRate > 0 ? streamRate : !stalled
    ? (typeof tps === 'number' && tps > 0 ? tps : engineSpeed && engineSpeed > 0 ? engineSpeed : null)
    : null;
  const effectivePhase = (frame.phase === 'answering' && hasContent === false && hasReasoning) ? 'thinking' : frame.phase;
  const prefill = frame.code === 'local-prefill' ? frame.text : frame.phase === 'waiting' && frame.code !== 'local-queued' ? progress : '';
  const tool = frame.phase === 'tool' && frame.args?.tool;
  const toolSeconds = Math.floor(((frame.elapsedMs ?? 0) + Math.max(0, now - frame.receivedAt)) / 1000);
  const label = prefill || (tool && toolSeconds >= 5 ? '正在等待工具 ' + tool + ' · ' + toolSeconds + ' 秒' : activeStatusWords(frame, rotation, {
    stageTitle,
    completedStages,
    enginePhase: enginePhase || null,
    tps: shownTps,
    stalledSec: stalled ? silentSec : 0,
    hasContent,
    hasReasoning,
  }));

  return (
    <div className="live-status" data-phase={effectivePhase} data-stalled={stalled ? 'true' : undefined} aria-live="off">
      <span className="live-status__pulse" aria-hidden="true"><i/><i/></span>
      <span className="live-status__verb" key={playful ? rotation : frame.code + String(frame.args?.target ?? '') + (stalled ? ':stalled' : '')} title={label}>{label}</span>
      {shownTps && (prefill || frame.phase === 'thinking' || frame.phase === 'preparing' || frame.phase === 'answering' || enginePhase === 'prompt' || enginePhase === 'generating')
        ? <span className="live-status__speed">{shownTps.toFixed(1)} tok/s</span>
        : null}
      <span className="live-status__time">{formatTurnElapsed(startedAt, now)}</span>
      <span className="live-status__tokens">{count ? tr('{0} tokens', [count.toLocaleString()]) : ''}</span>
    </div>
  );
}

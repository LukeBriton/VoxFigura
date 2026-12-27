import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  M27RealtimeController,
  realtimeRecordingEligibility,
  type RealtimeOptions,
  type RealtimeStepPayload,
} from '@/components/research/m27-realtime';

const HOP = 320;
const RATE = 16000;
const BEFORE = 0.01;
const AFTER = 0.02;

afterEach(() => { vi.unstubAllGlobals(); });

// Run the controller and its adapter, advancing capture and network delivery independently.
async function stream(options: Partial<RealtimeOptions> = {}, sampleRate = RATE) {
  const node = () => ({ connect() {}, disconnect() {}, start() {}, stop() {} });
  const processor = { ...node(), onaudioprocess: (_event: AudioProcessingEvent) => {} };
  const scheduled: number[] = [];
  const context = {
    state: 'running',
    sampleRate,
    currentTime: 0,
    createMediaStreamSource: node,
    createScriptProcessor: () => processor,
    createGain: () => ({ ...node(), gain: { value: 1, setValueAtTime() {}, linearRampToValueAtTime() {} } }),
    createBuffer: () => ({ copyToChannel: (pcm: Float32Array) => scheduled.push(pcm.length) }),
    createBufferSource: node,
    close: async () => {},
  };
  vi.stubGlobal('window', { AudioContext: class { constructor() { return context; } } });
  vi.stubGlobal('navigator', { mediaDevices: { getUserMedia: async () => ({ getTracks: () => [] }) } });
  let pending: { frames: number; synth: boolean; resolve: (res: Response) => void } | undefined;
  vi.stubGlobal('fetch', (_url: string, init: RequestInit) => new Promise<Response>((resolve) => {
    const body = JSON.parse(String(init.body));
    pending = { frames: body.emit_frames, synth: body.synthesize_audio, resolve };
  }));

  const onStep = vi.fn();
  const onError = vi.fn();
  const ctrl = new M27RealtimeController({
    includeTractGeometry: false, useTimbreModel: false, synthesizeAudio: true,
    delayTargetMs: 800, autoGain: false, speakerMode: 'input', speakerKey: '', ...options,
  }, { onStep, onError });
  await ctrl.start();

  function capture(length: number, value = AFTER) {
    context.currentTime += length / sampleRate;
    const input = new Float32Array(length).fill(value);
    processor.onaudioprocess({ inputBuffer: { getChannelData: () => input } } as unknown as AudioProcessingEvent);
  }

  async function deliver(firstFrame: number, expectedFrames = 12, patch: Partial<RealtimeStepPayload> = {}) {
    if (!pending) throw new Error('Expected a pending step');
    const { frames, synth, resolve } = pending;
    pending = undefined;
    expect(frames).toBe(expectedFrames);
    const sr = patch.audio_sr ?? 24000;
    const hop = sr / 50;
    const overlap = sr * 0.015;
    // Negative overlap sentinel, then one-based frame IDs in both the PCM and control rows.
    const pcm = new Int16Array(overlap + hop * frames).fill(-1);
    const rows = Array.from({ length: frames }, (_, i) => {
      const id = firstFrame + i + 1;
      pcm.fill(id, overlap + i * hop, overlap + (i + 1) * hop);
      return new Array<number>(27).fill(id);
    });
    resolve(Response.json({
      ok: true, emit_frames: frames, m27_50hz_pa: rows, audio_sr: sr, overlap_left_samples: overlap,
      pcm16le_base64: synth ? Buffer.from(pcm.buffer).toString('base64') : undefined, ...patch,
    }));
    await new Promise<void>((done) => setImmediate(done));
    expect(onError).not.toHaveBeenCalled();
  }

  return { ctrl, capture, deliver, scheduled, onStep };
}

describe('realtime recording window', () => {
  it.each(['before reply', 'after reply', 'off and back on'])('starts a new take %s', async (timing) => {
    const reopen = timing === 'off and back on';
    const { ctrl, capture, deliver, scheduled } = await stream({ keepRecording: reopen });
    capture(24 * HOP, BEFORE);
    if (timing === 'after reply') await deliver(0);
    if (reopen) {
      ctrl.updateOptions({ keepRecording: false });
      capture(4 * HOP, BEFORE);
    }
    ctrl.updateOptions({ keepRecording: true });
    if (timing !== 'after reply') await deliver(0);
    capture((reopen ? 8 : 12) * HOP);
    await deliver(12);
    ctrl.updateOptions({ keepRecording: true });
    capture(12 * HOP);
    await deliver(24);
    capture(4 * HOP);
    const out = ctrl.stop();
    const frames = reopen ? 8 : 12;
    expect(out.micPcm16k.length).toBe((frames + 16) * HOP);
    expect(out.micPcm16k.every(x => x === Math.fround(AFTER))).toBe(true);
    expect(out.synthPcm16k.length).toBe(frames * 480);
    expect(out.synthPcm16k.every((x, i) => x * 32768 === 37 - frames + Math.floor(i / 480))).toBe(true);
    expect(out.m27RowsPa.map(row => row[0])).toEqual(Array.from({ length: frames }, (_, i) => 37 - frames + i));
    expect(scheduled).toEqual([5760, 6120, 6120]);
  });

  it('does not restore cleared rows on a late reply, or disturb monitoring', async () => {
    const { ctrl, capture, deliver, scheduled } = await stream({ keepRecording: true });
    capture(24 * HOP);
    ctrl.updateOptions({ keepRecording: false });
    await deliver(0);
    const out = ctrl.stop();
    expect(scheduled).toEqual([5760]);
    expect(out.micPcm16k.length + out.synthPcm16k.length + out.m27RowsPa.length).toBe(0);
  });

  it.each([5599, 5600, 5601])('keeps %i new samples without attaching earlier synthesis', async (length) => {
    const { ctrl, capture, deliver } = await stream();
    capture(24 * HOP, BEFORE);
    ctrl.updateOptions({ keepRecording: true });
    await deliver(0);
    capture(12 * HOP);
    await deliver(12);
    capture(length - 12 * HOP);
    const out = ctrl.stop();
    expect(out.micPcm16k.length).toBe(length);
    expect(out.synthPcm16k.length).toBe(0);
    expect(out.m27RowsPa).toHaveLength(0);
    expect(realtimeRecordingEligibility(out)).toEqual({ mic: length >= 5600, synth: false });
  });

  it.each([4, 5, 6])('checks the 100 ms threshold using %i complete frames', async (frames) => {
    const { ctrl, capture, deliver } = await stream();
    const start = (11 - frames) * HOP + 1;
    capture(start, BEFORE);
    ctrl.updateOptions({ keepRecording: true });
    capture(24 * HOP - start);
    await deliver(0);
    capture(HOP);
    const out = ctrl.stop();
    expect(out.m27RowsPa).toHaveLength(frames);
    expect(out.firstFrameOffset16k).toBe(319);
    expect(out.synthPcm16k.length).toBe(479 + frames * 480);
    expect(realtimeRecordingEligibility(out)).toEqual({ mic: true, synth: frames >= 5 });
  });

  it.each([
    [700, 8, 10], [800, 12, 12], [900, 15, 12],
    [1000, 18, 12], [1500, 14, 34], [2000, 16, 48],
  ] as const)('aligns full frames to a partial start at %i ms', async (delayTargetMs, look, emit) => {
    const { ctrl, capture, deliver, scheduled } = await stream({ delayTargetMs });
    capture(256, BEFORE);
    ctrl.updateOptions({ keepRecording: true });
    const length = Math.ceil((look + emit) * HOP / 256) * 256 - 256;
    capture(length);
    await deliver(0, emit);
    const out = ctrl.stop();
    expect(scheduled).toEqual([emit * 480]);
    expect(out.micPcm16k.length).toBe(length);
    expect(out.micPcm16k[0]).toBe(Math.fround(AFTER));
    expect(out.synthPcm16k.length).toBe(96 + (emit - 1) * 480);
    expect(out.synthPcm16k.subarray(0, 96).every(x => x === 0)).toBe(true);
    expect(out.synthPcm16k[96] * 32768).toBe(2);
    expect(out.m27RowsPa[0][0]).toBe(2);
    expect(out.m27RowsPa).toHaveLength(emit - 1);
  });

  it('stops both prefixes at an input gap even if playback continues', async () => {
    const { ctrl, capture, deliver, onStep } = await stream({ keepRecording: true });
    capture(24 * HOP);
    capture(99 * HOP);
    await deliver(0);
    capture(HOP);
    await deliver(48, 64);
    const out = ctrl.stop();
    expect(onStep.mock.calls[1][1].skippedInputMs).toBe(720);
    expect(out.micPcm16k.length).toBe(124 * HOP);
    expect(out.synthPcm16k.length).toBe(12 * 480);
    expect(out.m27RowsPa).toHaveLength(12);
  });

  it('keeps 16 kHz audio without controls and never splices another sample rate into it', async () => {
    const { ctrl, capture, deliver } = await stream({ keepRecording: true });
    capture(24 * HOP);
    await deliver(0, 12, { audio_sr: RATE, m27_50hz_pa: undefined });
    capture(12 * HOP);
    await deliver(12, 12, { audio_sr: RATE });
    capture(12 * HOP);
    await deliver(24);
    const out = ctrl.stop();
    expect(out.synthSampleRate).toBe(RATE);
    expect(out.synthPcm16k.length).toBe(24 * HOP);
    expect(out.synthPcm16k.at(-1)! * 32768).toBe(24);
    expect(out.m27RowsPa).toHaveLength(0);
  });

  it('keeps continuous control rows when synthesis starts later', async () => {
    const { ctrl, capture, deliver } = await stream({ keepRecording: true, synthesizeAudio: false });
    capture(12 * HOP);
    await deliver(0, 9);
    ctrl.updateOptions({ synthesizeAudio: true });
    capture(21 * HOP);
    await deliver(9);
    const out = ctrl.stop();
    expect(out.m27RowsPa).toHaveLength(21);
    expect(out.synthPcm16k.length).toBe(0);
  });

  it('does not splice around a malformed audio block or lose its valid rows', async () => {
    const { ctrl, capture, deliver } = await stream({ keepRecording: true });
    capture(24 * HOP);
    await deliver(0);
    capture(12 * HOP);
    await deliver(12, 12, { overlap_left_samples: 359 });
    capture(12 * HOP);
    await deliver(24);
    const out = ctrl.stop();
    expect(out.m27RowsPa).toHaveLength(36);
    expect(out.synthPcm16k.length).toBe(12 * 480);
  });

  it('uses the resampled microphone clock at 48 kHz', async () => {
    const { ctrl, capture, deliver } = await stream({}, 48000);
    capture(768, BEFORE);
    ctrl.updateOptions({ keepRecording: true });
    capture(24 * HOP * 3 - 768);
    await deliver(0);
    const out = ctrl.stop();
    expect(out.m27RowsPa[0][0]).toBe(2);
    expect(out.micPcm16k.length).toBe(24 * HOP - 256);
    expect(out.firstFrameOffset16k).toBe(64);
  });

  it.each([959999, 960000, 960001])('caps %i microphone samples and ignores delivery after stop', async (n) => {
    const { ctrl, capture, deliver, scheduled, onStep } = await stream({ keepRecording: true });
    capture(n);
    const out = ctrl.stop();
    await deliver(Math.floor(n / HOP) - 12 - 64, 64);
    expect(out.micPcm16k.length).toBe(Math.min(n, 960000));
    expect(out.synthPcm16k.length + out.m27RowsPa.length).toBe(0);
    expect(scheduled).toHaveLength(0);
    expect(onStep).not.toHaveBeenCalled();
  });

  it.each([0, 256])('caps frames after ring wrap with an initial offset of %i samples', async (start) => {
    const { ctrl, capture, deliver } = await stream({ keepRecording: start === 0 });
    if (start) {
      capture(start, BEFORE);
      ctrl.updateOptions({ keepRecording: true });
    }
    for (let frame = 0; frame < 3000; frame += 64) {
      capture(frame ? 64 * HOP : 76 * HOP - start);
      await deliver(frame, 64);
    }
    const out = ctrl.stop();
    expect(out.micPcm16k.length).toBe(960000);
    expect(out.m27RowsPa).toHaveLength(start ? 2999 : 3000);
    expect(out.m27RowsPa.at(-1)![0]).toBe(3000);
    expect(out.synthPcm16k.length).toBe(start ? 96 + 2999 * 480 : 1440000);
    expect(out.synthPcm16k.at(-1)! * 32768).toBe(3000);
  });

  it('accepts an early core delivered after input reached the 60 s limit', async () => {
    const { ctrl, capture, deliver } = await stream({ keepRecording: true });
    capture(24 * HOP, BEFORE);
    capture(960000);
    await deliver(0);
    const out = ctrl.stop();
    expect(out.micPcm16k.length).toBe(960000);
    expect(out.micPcm16k[0]).toBe(Math.fround(BEFORE));
    expect(out.synthPcm16k.length).toBe(12 * 480);
    expect(out.m27RowsPa).toHaveLength(12);
  });
});

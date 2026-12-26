import { afterEach, describe, expect, it, vi } from 'vitest';
import { denoiseChannel48k } from '@/data/browser-dpdfnet';
import type { AnalysisRequest, AnalysisResponse } from '@/data/browser-audio-analysis.worker';

// Isolate frame scheduling and overlap-add from the model's suppression.
const graph = vi.hoisted(() => ({ calls: 0, live: 0, failAt: -1 }));
vi.mock('@/data/browser-models', () => ({ browserModelBytes: async () => new Uint8Array() }));
vi.mock('@/data/browser-model-metadata', () => ({
  modelMetadata: () => new Map([
    ['state_size', String(4 * 481 * 2)], ['erb_norm_init', '0'], ['spec_norm_init', '0'],
  ]),
}));
vi.mock('@/data/browser-onnx', () => {
  class Tensor {
    constructor(_type: string, readonly data: Float32Array) { graph.live++; }
    dispose() { graph.live--; }
  }
  return {
    Tensor,
    browserSession: async () => ({
      async run({ spec, state_in }: { spec: Tensor; state_in: Tensor }) {
        if (++graph.calls === graph.failAt) throw new Error('inference failed');
        const state = state_in.data.slice();
        const output = state.slice(0, spec.data.length);
        state.copyWithin(0, spec.data.length);
        state.set(spec.data, state.length - spec.data.length);
        return { spec_e: new Tensor('float32', output), state_out: new Tensor('float32', state) };
      },
    }),
  };
});
vi.mock('@/data/browser-analysis-frontends', () => ({}));
vi.mock('@/data/browser-vox2tract', () => ({}));

afterEach(() => {
  vi.unstubAllGlobals();
  graph.calls = 0;
  graph.failAt = -1;
  expect(graph.live).toBe(0);
});

describe('offline DPDFNet tail', () => {
  it('processes both ends of a short stereo file before applying shared gain', async () => {
    const channels = [new Float32Array(1439), new Float32Array(1439)];
    channels[0][0] = -0.125;
    channels[1][1438] = 0.25;
    const worker = { onmessage: (_event: { data: AnalysisRequest }) => {}, postMessage: (_reply: AnalysisResponse) => {} };
    vi.stubGlobal('self', worker);
    await import('@/data/browser-audio-analysis.worker');
    for (const normalize of [false, true]) {
      const reply = await new Promise<AnalysisResponse>((resolve) => {
        worker.postMessage = resolve;
        worker.onmessage({ data: { kind: 'denoise', id: Number(normalize), channels, normalize } });
      });
      if ('error' in reply) throw new Error(reply.error);
      const [left, right] = reply.result as Float32Array[];
      expect(left[0]).toBeCloseTo(normalize ? -0.4 : -0.125, 6);
      expect(right[1438]).toBeCloseTo(normalize ? 0.8 : 0.25, 6);
      expect(left[1438]).toBeCloseTo(0, 6);
      expect(right[0]).toBeCloseTo(0, 6);
    }
    expect(graph.calls).toBe(2 * 2 * 8);
  });

  it.each([1, 479, 480, 481, 959, 960, 961, 1439, 1440, 1441, 24121])(
    'preserves the reference prefix and covers all %i samples in complete mode', async (n) => {
      const x = Float32Array.from({ length: n }, (_, i) => -0.25 + 0.75 * i / n);
      const reference = await denoiseChannel48k(x, () => {});
      expect(graph.calls).toBe(Math.floor(n / 480) + 3);
      const legacy = await denoiseChannel48k(x, () => {}, 'legacy');
      expect(legacy).toEqual(reference);
      const k = Math.max(0, Math.floor(n / 480) - 2) * 480;
      expect(legacy.subarray(k).every(v => v === 0)).toBe(true);
      graph.calls = 0;
      const y = await denoiseChannel48k(x, () => {}, 'complete');
      expect(graph.calls).toBe(Math.ceil(n / 480) + 5);
      expect(y.length).toBe(n);
      expect(y.subarray(0, k)).toEqual(legacy.subarray(0, k));
      const pcm = x.map(v => Math.round(v * (v < 0 ? 32768 : 32767)) / 32768);
      expect(y.every((v, i) => Math.abs(v - pcm[i]) < 2e-6)).toBe(true);
    },
  );

  it('can cancel or reject during the extra frames without leaking tensors', async () => {
    const x = new Float32Array(22 * 480); // 25 legacy frames, 27 complete frames
    await expect(denoiseChannel48k(x, () => {
      if (graph.calls === 25) throw new Error('cancelled');
    }, 'complete')).rejects.toThrow('cancelled');
    expect(graph.calls).toBe(25);
    expect(graph.live).toBe(0);
    graph.calls = 0;
    graph.failAt = 26;
    await expect(denoiseChannel48k(x, () => {}, 'complete')).rejects.toThrow('inference failed');
  });

  it('rejects invalid samples and unsupported modes before inference', async () => {
    for (const x of [new Float32Array(), Float32Array.of(NaN)]) {
      await expect(denoiseChannel48k(x, () => {}, 'complete')).rejects.toThrow();
    }
    // @ts-expect-error An untyped caller can supply an unsupported mode.
    await expect(denoiseChannel48k(Float32Array.of(0), () => {}, 'unknown')).rejects.toThrow();
    expect(graph.calls).toBe(0);
  });
});

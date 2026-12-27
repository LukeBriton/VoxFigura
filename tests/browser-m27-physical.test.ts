import { afterEach, describe, expect, it, vi } from 'vitest';
import { defaultVtlTransport } from '@vocalcut/model-adapters';
import { resynthesizeBrowserPhysicalWav } from '@/components/research/browser-m27-resynthesis';
import { encodeMonoWavBase64 } from '@/data/wav-encoding';

function frame(hz: number, pressure: number) {
  const row = Array<number>(27).fill(0);
  row[17] = hz;
  row[18] = pressure;
  return row;
}

describe('browser physical recording resynthesis', () => {
  afterEach(() => { vi.restoreAllMocks(); });

  it('requests the WASM physical mode and returns its WAV at the recording frame rate', async () => {
    const signal = new AbortController().signal;
    const wav = encodeMonoWavBase64(new Float32Array(1920), 48_000);
    const request = vi.spyOn(defaultVtlTransport, 'requestSynthesizeRaw').mockResolvedValueOnce({
      ok: true, value: { kind: 'json', data: { wav_base64: wav } },
    });

    const result = await resynthesizeBrowserPhysicalWav({
      rows: [frame(155, 700), frame(600, 0)], matchSpeakerF0: false, audioGain: 'original', signal,
    });

    expect(request).toHaveBeenCalledTimes(1);
    expect(request).toHaveBeenCalledWith(expect.objectContaining({
      synth_mode: 'physical', speaker: 'JD2', step_hz: 50, sample_count: 1920, audio_gain: 'original',
      f0_hz: [155, 600], pressure_pa: [700, 0],
    }), expect.objectContaining({ signal }));
    expect(result.type).toBe('audio/wav');
    expect(Buffer.from(await result.arrayBuffer()).toString('base64')).toBe(wav);
  });

  it('lets VTL validate pitch and pressure without changing the requested values', async () => {
    const request = vi.spyOn(defaultVtlTransport, 'requestSynthesizeRaw').mockResolvedValueOnce({
      ok: false, error: { code: 'out_of_range', field: 'f0_hz[0]', hint: 'Pitch outside renderer range' },
    });
    await expect(resynthesizeBrowserPhysicalWav({
      rows: [frame(615, 600), frame(39, -1), frame(120, 1601)], matchSpeakerF0: false, audioGain: 'peak',
    })).rejects.toThrow('Pitch outside renderer range');
    expect(request.mock.calls[0][0]).toMatchObject({
      synth_mode: 'physical', f0_hz: [615, 39, 120], pressure_pa: [600, -1, 1601],
    });
  });

  it('rejects empty tracks locally and forwards physical renderer errors', async () => {
    const request = vi.spyOn(defaultVtlTransport, 'requestSynthesizeRaw').mockResolvedValueOnce({
      ok: false, error: { code: 'validation_error', hint: 'Invalid tract frame' },
    });
    const options = { matchSpeakerF0: false, audioGain: 'peak' } as const;
    await expect(resynthesizeBrowserPhysicalWav({ ...options, rows: [] })).rejects.toThrow();
    expect(request).not.toHaveBeenCalled();
    await expect(resynthesizeBrowserPhysicalWav({ ...options, rows: [frame(120, 500)] }))
      .rejects.toThrow('Invalid tract frame');
    expect(request).toHaveBeenCalledTimes(1);
  });
});

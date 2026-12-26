import { unzipSync } from 'fflate';
import { describe, expect, it } from 'vitest';
import {
  buildStimulusCsv,
  buildStimulusZip,
  plannedStimulusRateHz,
  prepareStimulusWav,
  stimulusAudioMetadata,
} from '@/components/research/continuum-media';

// A mono PCM16 file with a padded odd-sized chunk before fmt.
function wav(rate: number, samples = rate / 20): File {
  const buf = new ArrayBuffer(54 + samples * 2);
  const v = new DataView(buf);
  const tag = (offset: number, text: string) => new Uint8Array(buf, offset, 4).set(new TextEncoder().encode(text));
  tag(0, 'RIFF');
  v.setUint32(4, buf.byteLength - 8, true);
  tag(8, 'WAVE');
  tag(12, 'JUNK');
  v.setUint32(16, 1, true);
  tag(22, 'fmt ');
  v.setUint32(26, 16, true);
  v.setUint16(30, 1, true);
  v.setUint16(32, 1, true);
  v.setUint32(34, rate, true);
  v.setUint32(38, rate * 2, true);
  v.setUint16(42, 2, true);
  v.setUint16(44, 16, true);
  tag(46, 'data');
  v.setUint32(50, samples * 2, true);
  if (samples) v.setInt16(54, -1234, true);
  return new File([buf], 'render.wav', { type: 'audio/wav' });
}

const cells = [
  { key: '1-1', filename: 'a.wav', durationS: null },
  { key: '2-1', filename: 'b.wav', durationS: 0.17 },
  { key: '3-1', filename: 'c.wav', durationS: null },
];

describe('continuum stimulus sample rates', () => {
  it('plans the delivered file rate independently of the analysis rate', () => {
    expect(plannedStimulusRateHz('neural', false)).toBe(24000);
    expect(plannedStimulusRateHz('neural', true)).toBe(48000);
    for (const web of [false, true]) expect(plannedStimulusRateHz('vtl', web)).toBe(48000);
    const plan = stimulusAudioMetadata(cells, {}, 24000);
    expect(plan.stimulus_sample_rate_status).toBe('planned');
    expect(plan.rows[1]).toMatchObject({ sample_rate_hz: 24000, sample_rate_source: 'planned', duration_ms: 170 });
    expect(plan.rows[0].duration_ms).toBeUndefined();
    expect(plan.rows.every(row => row.num_samples === undefined)).toBe(true);
  });

  it('uses only current cells and leaves unrendered sample counts unknown', async () => {
    const a = await prepareStimulusWav('a.wav', wav(16000));
    const stale = await prepareStimulusWav('old.wav', wav(48000));
    const partial = stimulusAudioMetadata(cells, {
      '1-1': a.header, '2-1': stale.header, '7-1': stale.header,
    }, 24000);
    expect(partial.stimulus_sample_rate_hz).toBe(16000);
    expect(partial.stimulus_sample_rate_status).toBe('partial');
    expect(partial.rows[0]).toMatchObject({ sample_rate_source: 'wav', num_samples: 800 });
    expect(partial.rows[1]).toMatchObject({ filename: 'b.wav', sample_rate_source: 'planned', duration_ms: 170 });
    expect(partial.rows[1].num_samples).toBeUndefined();
  });

  it('retains a nominal rate and exposes each actual rate in mixed batches', async () => {
    const a = await prepareStimulusWav('a.wav', wav(48000));
    const b = await prepareStimulusWav('b.wav', wav(16000));
    const measured = { '1-1': a.header, '2-1': b.header };
    for (const subset of [cells, cells.slice(0, 2).reverse()]) {
      const mixed = stimulusAudioMetadata(subset, measured, 24000);
      expect(mixed.stimulus_sample_rate_status).toBe('mixed');
      expect(mixed.stimulus_sample_rate_hz).toBe(24000);
      expect(mixed.rows.find(row => row.filename === 'a.wav')?.sample_rate_hz).toBe(48000);
      expect(mixed.rows.find(row => row.filename === 'b.wav')).toMatchObject({ sample_rate_hz: 16000, duration_ms: 50 });
      if (subset.length === 3) expect(mixed.rows[2].sample_rate_source).toBe('planned');
    }
  });

  it.each([16000, 24000, 48000])('uses the final %i Hz file for JSON, CSV and ZIP bytes', async rate => {
    const file = wav(rate);
    const entry = await prepareStimulusWav('a.wav', file);
    const { rows, ...rates } = stimulusAudioMetadata(cells.slice(0, 1), { '1-1': entry.header }, 44100);
    expect(rates).toEqual({ stimulus_sample_rate_hz: rate, stimulus_sample_rate_status: 'measured' });
    const csvText = buildStimulusCsv([{ ...rows[0], step_a: 1, step_b: 1, f0_hz: 130 }]);
    const zip = await buildStimulusZip({
      wavFiles: [entry], csvText, bundleJson: JSON.stringify({ ...rates, acoustic_table: rows }),
    });
    const packed = unzipSync(new Uint8Array(await zip.arrayBuffer()));
    const decoded = new TextDecoder();
    expect(packed['wav/a.wav']).toEqual(new Uint8Array(await file.arrayBuffer()));
    expect(decoded.decode(packed['acoustic_table.csv'])).toContain(['1,1,a.wav', rate, rate / 20, 130, 50].join(','));
    expect(JSON.parse(decoded.decode(packed['manifest.json'])).acoustic_table[0]).toMatchObject({
      sample_rate_hz: rate, sample_rate_source: 'wav', num_samples: rate / 20, duration_ms: 50,
    });
  });

  it('refuses a missing or empty WAV payload before packing', async () => {
    await expect(prepareStimulusWav('bad.wav', new File(['bad'], 'bad.wav'))).rejects.toThrow();
    await expect(prepareStimulusWav('empty.wav', wav(24000, 0))).rejects.toThrow();
  });

  it('still packs a caller-supplied File without re-encoding', async () => {
    const file = wav(44100);
    const zip = await buildStimulusZip({ wavFiles: [{ filename: 'a.wav', wav: file }], csvText: '', bundleJson: '{}' });
    const members = unzipSync(new Uint8Array(await zip.arrayBuffer()));
    expect(members['wav/a.wav']).toEqual(new Uint8Array(await file.arrayBuffer()));
  });
});

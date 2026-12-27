import { afterEach, describe, expect, it } from 'vitest';
import { m27Reconstruction, m27Session, resetM27SessionSource } from '@/components/research/m27-session';

describe('M27 recording request ownership', () => {
  afterEach(() => resetM27SessionSource(''));

  it.each(['reconstruct', 'resynthesize', 'arranger'] as const)(
    'releases %s on reset even when history reuses the same recording',
    (action) => {
      const file = new Blob(['audio']);
      m27Session.sourceFile.value = file;
      const old = m27Reconstruction.begin(action);
      expect(old.isCurrent()).toBe(true);
      expect(m27Reconstruction.workingAction.value).toBe(action);

      resetM27SessionSource('restored.wav');
      m27Session.sourceFile.value = file;
      expect(old.isCurrent()).toBe(false);
      expect(m27Reconstruction.working.value).toBe(false);
    },
  );

  it('discards both late success and late failure without unlocking a newer run', async () => {
    for (const fail of [false, true]) {
      m27Session.sourceFile.value = new Blob(['old']);
      const old = m27Reconstruction.begin('reconstruct');
      const delivery = Promise.resolve().then(() => {
        if (fail) throw new Error('old error');
        if (old.isCurrent()) m27Session.rows.value = [[1]];
      }).catch((error) => {
        if (old.isCurrent()) m27Session.status.value = error.message;
      }).finally(old.finish);

      resetM27SessionSource('short.wav');
      m27Session.sourceFile.value = new Blob(['new']);
      const next = m27Reconstruction.begin('arranger');
      m27Session.status.value = 'working';
      await delivery;
      expect(m27Session.rows.value).toEqual([]);
      expect(m27Session.status.value).toBe('working');
      expect(m27Reconstruction.workingAction.value).toBe('arranger');
      expect(next.isCurrent()).toBe(true);
      next.finish();
      expect(next.isCurrent()).toBe(false);
      expect(m27Reconstruction.working.value).toBe(false);
    }
  });

  it('checks source identity and lets a same-source invalidation keep completed rows', () => {
    m27Session.sourceFile.value = new Blob(['a']);
    const old = m27Reconstruction.begin('reconstruct');
    m27Session.sourceFile.value = new Blob(['b']);
    expect(old.isCurrent()).toBe(false);
    old.finish();
    expect(m27Reconstruction.working.value).toBe(false);

    m27Session.rows.value = [[2]];
    const pending = m27Reconstruction.begin('resynthesize');
    m27Reconstruction.invalidate();
    expect(pending.isCurrent()).toBe(false);
    expect(m27Session.rows.value).toEqual([[2]]);
    expect(m27Reconstruction.workingAction.value).toBeNull();
  });
});

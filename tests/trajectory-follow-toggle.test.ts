import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { compile, type VNode } from 'vue';
import { describe, expect, it } from 'vitest';

// Exercise the actual button bindings without mounting the audio workbench.
const view = readFileSync(resolve('src/components/research/ResearchMainView.vue'), 'utf8');
const buttons = view.match(/<button\b[\s\S]*?<\/button>/g) ?? [];
function renderButton(binding: string) {
  const template = buttons.find(button => button.includes(binding));
  if (!template) throw new Error('Missing button with ' + binding);
  return compile(template, { isCustomElement: tag => tag === 'IconSvg' }) as (ctx: object) => VNode;
}
const toggle = renderButton(':aria-pressed="followImportedTract"');
const reset = renderButton('@click="resetSelectedPhonemePose"');
const t = (key: string) => key;

describe('vocal-tract trajectory follow', () => {
  it.each([
    { frames: 'missing', displayedTractFrames: undefined },
    { frames: 'empty', displayedTractFrames: [] },
  ])('keeps a working exit when frames are $frames', ({ displayedTractFrames }) => {
    const state = { displayedTractFrames, followingSynthesis: false, followImportedTract: true, t };
    const button = toggle(state);
    expect(button.type).toBe('button');
    expect(button.props).toMatchObject({ type: 'button', 'aria-pressed': true });
    expect(button.props?.disabled).toBeFalsy();
    expect(button.children).toBe('research.main.ui.followTrajBtn');
    expect(button.props?.title).toBe('research.main.ui.followEmptyNote');
    button.props?.onClick();
    expect(state.followImportedTract).toBe(false);
    expect(toggle(state).type).not.toBe('button');
  });

  it.each([true, false])('preserves follow when frames return (synthesis %s)', followingSynthesis => {
    const state = { displayedTractFrames: [0], followingSynthesis, followImportedTract: false, t };
    const button = toggle(state);
    expect(button.children).toBe(followingSynthesis ? 'research.main.ui.synthTrajBtn' : 'research.main.ui.recTrajBtn');
    expect(button.props?.['aria-pressed']).toBe(false);
    button.props?.onClick();
    state.displayedTractFrames = [];
    expect(toggle(state).props?.['aria-pressed']).toBe(true);
    state.displayedTractFrames = [0];
    expect(toggle(state).children).toBe(button.children);
    expect(toggle(state).props?.['aria-pressed']).toBe(true);
    toggle(state).props?.onClick();
    expect(toggle(state).props?.['aria-pressed']).toBe(false);
  });

  it('keeps the drawer reset disabled while following, playing or previewing a pose', () => {
    const disabled = (following: boolean, playing: boolean, pose: object | null) => reset({
      followImportedTract: following, store: { isPlaying: { value: playing } }, importedTractParams: pose,
      primarySelectedEntry: null, resetSelectedPhonemePose: () => {}, t,
    }).props?.disabled;
    expect(disabled(true, false, null)).toBe(true);
    expect(disabled(false, true, null)).toBe(true);
    expect(disabled(false, false, {})).toBe(true);
    expect(disabled(false, false, null)).toBe(false);
  });
});

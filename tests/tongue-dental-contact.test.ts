import { describe, expect, it, vi } from 'vitest';
import { displayLips } from '../packages/vocal-tract-view/geometry.mjs';

type Mesh = { name: string; vertices: number[]; triangles: number[] };

// Supply a single known face in place of the anatomical loft. Keep both contact solvers real.
vi.mock('../packages/vocal-tract-view/anatomy.mjs', () => ({
  tongueEnvelope: ({ meshes }: { meshes: Mesh[] }) => ({
    mesh: meshes[0], dorsal: [], contour: [], outline: [], belly: [],
  }),
}));

function display(low: number, high: number, withTeeth = true, options = {}): Mesh {
  // The open lips pull x from 5.7 to 5.10 cm without changing y or z.
  const lip = (name: string, y: number) => ({
    name, ribs: 2, points: 5, triangles: [],
    vertices: [-1, 1].flatMap(z => Array.from({ length: 5 }, () => [5.12, y, z]).flat()),
  });
  const tongue = {
    name: 'tongue', triangles: [0, 1, 2],
    vertices: [5.7, low, low, 5.7, low, high, 5.7, high, low],
  };
  // Tooth box spans x = 4.9..5.2 and y,z = -0.2..0.2. Each rib ends with a gum point.
  const tooth = {
    name: 'lower_teeth', ribs: 2, points: 5, triangles: [],
    vertices: [-0.2, 0.2].flatMap(z => [4.9, -0.2, z, 5.2, -0.2, z, 5.2, 0.2, z, 4.9, 0.2, z, 4.9, 0, z]),
  };
  const state = {
    meshes: [tongue, lip('upper_lip', 1), lip('lower_lip', -1), ...(withTeeth ? [tooth] : [])],
    contours: { upper_cover: [], lower_cover: [], upper_lip: [[5.12, 1]], lower_lip: [[5.12, -1]] },
  };
  const input = structuredClone(state);
  const result = displayLips(state, options);
  expect(state).toEqual(input);
  return result.meshes[0];
}

describe('3D tongue contact after lip adjustment', () => {
  it('removes a face moved entirely inside a tooth', () => {
    expect(display(-0.1, 0.1).triangles).toEqual([]);
    expect(display(-0.1, 0.1, false).triangles).toEqual([0, 1, 2]);
  });

  it('cuts a crossing even when all three vertices and the centroid stay outside', () => {
    const { vertices: v, triangles: t } = display(-0.75, 0.75);
    let area = 0;
    for (let i = 0; i < t.length; i += 3) {
      const [a, b, c] = t.slice(i, i + 3).map(index => 3 * index);
      for (const j of [a, b, c]) expect(v[j]).toBeCloseTo(5.1, 10);
      const dy = (j: number) => v[j + 1] - v[a + 1];
      const dz = (j: number) => v[j + 2] - v[a + 2];
      const signed = (dz(b) * dy(c) - dy(b) * dz(c)) / 2;
      expect(signed).toBeGreaterThan(0);
      area += signed;
    }
    // The original triangle covers exactly half the tooth's square cross-section.
    expect(area).toBeCloseTo((1.5 ** 2 - 0.4 ** 2) / 2, 10);
  });

  it.each([0.25, 0.35])('preserves disjoint or tangent faces with overlapping bounds (%s)', high => {
    expect(display(-0.75, high)).toEqual(display(-0.75, high, false));
  });

  it('does not change sagittal or section preview geometry', () => {
    for (const options of [{ surface: false }, { sectionPreview: true }]) {
      const mesh = display(-0.1, 0.1, true, options);
      expect(mesh.triangles).toEqual([0, 1, 2]);
      expect(mesh.vertices[0]).toBe(5.7);
    }
  });
});

import * as THREE from "three";

export interface CastMetalTextureSet {
  roughnessMap: THREE.CanvasTexture;
  metalnessMap: THREE.CanvasTexture;
  normalMap: THREE.CanvasTexture;
  dispose: () => void;
}

function hash2D(x: number, y: number): number {
  const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123;
  return s - Math.floor(s);
}

function valueNoise(x: number, y: number): number {
  const xi = Math.floor(x);
  const yi = Math.floor(y);
  const xf = x - xi;
  const yf = y - yi;
  const u = xf * xf * (3 - 2 * xf);
  const v = yf * yf * (3 - 2 * yf);
  const n00 = hash2D(xi, yi);
  const n10 = hash2D(xi + 1, yi);
  const n01 = hash2D(xi, yi + 1);
  const n11 = hash2D(xi + 1, yi + 1);
  const nx0 = n00 * (1 - u) + n10 * u;
  const nx1 = n01 * (1 - u) + n11 * u;
  return nx0 * (1 - v) + nx1 * v;
}

function fbm(x: number, y: number): number {
  let total = 0;
  let amp = 0.5;
  let freq = 1.0;
  for (let o = 0; o < 4; o++) {
    total += valueNoise(x * freq, y * freq) * amp;
    freq *= 2.05;
    amp *= 0.5;
  }
  return total;
}

/** Generate procedural cast-metal PBR maps (roughness, metalness, tangent normal) on 256x256 canvases. */
export function createCastMetalTextures(size = 256): CastMetalTextureSet {
  const heightField = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      // Combine isotropic investment-cast grain with fine directional brushed streaks
      const grain = fbm(x * 0.08, y * 0.08);
      const micro = fbm(x * 0.24, y * 0.24) * 0.45;
      const brush = valueNoise(x * 0.04, y * 0.55) * 0.25;
      heightField[y * size + x] = grain * 0.55 + micro + brush;
    }
  }

  const makeTex = (drawFn: (data: Uint8ClampedArray) => void): THREE.CanvasTexture => {
    const canvas = document.createElement("canvas");
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext("2d");
    if (ctx) {
      const img = ctx.createImageData(size, size);
      drawFn(img.data);
      ctx.putImageData(img, 0, 0);
    }
    const tex = new THREE.CanvasTexture(canvas);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(2, 3);
    tex.needsUpdate = true;
    return tex;
  };

  // Roughness map: [72..152] (~0.28..0.60 roughness for cast/brushed alloy)
  const roughnessMap = makeTex((data) => {
    for (let i = 0; i < size * size; i++) {
      const h = Math.max(0, Math.min(1, heightField[i]));
      const val = Math.round(72 + (1 - h) * 80);
      const o = i * 4;
      data[o] = val;
      data[o + 1] = val;
      data[o + 2] = val;
      data[o + 3] = 255;
    }
  });

  // Metalness map: [200..245] (~0.78..0.96 metallic)
  const metalnessMap = makeTex((data) => {
    for (let i = 0; i < size * size; i++) {
      const h = Math.max(0, Math.min(1, heightField[i]));
      const val = Math.round(200 + h * 45);
      const o = i * 4;
      data[o] = val;
      data[o + 1] = val;
      data[o + 2] = val;
      data[o + 3] = 255;
    }
  });

  // Tangent-space normal map via central finite differences of heightField
  const normalMap = makeTex((data) => {
    const strength = 2.6;
    for (let y = 0; y < size; y++) {
      const ym = (y - 1 + size) % size;
      const yp = (y + 1) % size;
      for (let x = 0; x < size; x++) {
        const xm = (x - 1 + size) % size;
        const xp = (x + 1) % size;
        const dx = (heightField[y * size + xp] - heightField[y * size + xm]) * strength;
        const dy = (heightField[yp * size + x] - heightField[ym * size + x]) * strength;
        const invLen = 1.0 / Math.sqrt(dx * dx + dy * dy + 1.0);
        const nx = -dx * invLen;
        const ny = -dy * invLen;
        const nz = invLen;
        const o = (y * size + x) * 4;
        data[o] = Math.round((nx * 0.5 + 0.5) * 255);
        data[o + 1] = Math.round((ny * 0.5 + 0.5) * 255);
        data[o + 2] = Math.round((nz * 0.5 + 0.5) * 255);
        data[o + 3] = 255;
      }
    }
  });

  return {
    roughnessMap,
    metalnessMap,
    normalMap,
    dispose: () => {
      roughnessMap.dispose();
      metalnessMap.dispose();
      normalMap.dispose();
    },
  };
}

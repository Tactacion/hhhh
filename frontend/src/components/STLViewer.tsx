import React, { useRef, useEffect, useState, useMemo, useCallback } from 'react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import { EffectComposer, Bloom } from '@react-three/postprocessing';
import { BlendFunction, KernelSize } from 'postprocessing';
import * as THREE from 'three';
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js';
import type { STLFileInfo, DisplacementField, NoFlyZone } from '../types';
import '../shaders/FresnelMaterial';
import { NoFlyZoneOverlay } from './NoFlyZones';

interface STLViewerProps {
  stlFiles: STLFileInfo[];
  caseId: string;
  selectedStructure: string | null;
  onStructureSelect: (structure: STLFileInfo, coordinates?: { x: number; y: number; z: number }) => void;
  onHoverChange?: (name: string | null) => void;
  displacementField?: DisplacementField | null;
  brainBounds?: THREE.Box3 | null;
  xrayMode?: boolean;
  noFlyZones?: NoFlyZone[];
  locked?: boolean;
}

// ── Trilinear interpolation into displacement grid ────────────────────────────
function trilinearInterp(field: DisplacementField, nx: number, ny: number, nz: number): [number, number, number] {
  const N = field.length;
  const fx = ((nx + 1) / 2) * (N - 1);
  const fy = ((ny + 1) / 2) * (N - 1);
  const fz = ((nz + 1) / 2) * (N - 1);
  const i0 = Math.max(0, Math.min(N - 2, Math.floor(fx)));
  const j0 = Math.max(0, Math.min(N - 2, Math.floor(fy)));
  const k0 = Math.max(0, Math.min(N - 2, Math.floor(fz)));
  const tx = fx - i0, ty = fy - j0, tz = fz - k0;
  const r: [number, number, number] = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    r[c] =
      field[i0  ][j0  ][k0  ][c]*(1-tx)*(1-ty)*(1-tz) +
      field[i0+1][j0  ][k0  ][c]*   tx *(1-ty)*(1-tz) +
      field[i0  ][j0+1][k0  ][c]*(1-tx)*   ty *(1-tz) +
      field[i0+1][j0+1][k0  ][c]*   tx *   ty *(1-tz) +
      field[i0  ][j0  ][k0+1][c]*(1-tx)*(1-ty)*   tz  +
      field[i0+1][j0  ][k0+1][c]*   tx *(1-ty)*   tz  +
      field[i0  ][j0+1][k0+1][c]*(1-tx)*   ty *   tz  +
      field[i0+1][j0+1][k0+1][c]*   tx *   ty *   tz;
  }
  return r;
}

// ── Single mesh ───────────────────────────────────────────────────────────────
function STLMesh({
  url, name, isSelected, isHovered, onSelect, onHover, onUnhover,
  index, onBboxUpdate, displacementField, brainBounds, xrayMode,
}: {
  url: string; name: string;
  isSelected: boolean; isHovered: boolean;
  onSelect: (coords?: { x: number; y: number; z: number }) => void;
  onHover: () => void; onUnhover: () => void;
  index: number;
  onBboxUpdate?: (bbox: THREE.Box3) => void;
  displacementField?: DisplacementField | null;
  brainBounds?: THREE.Box3 | null;
  xrayMode?: boolean;
}) {
  const [geometry, setGeometry] = useState<THREE.BufferGeometry | null>(null);
  const matRef = useRef<any>(null);
  const origPos = useRef<Float32Array | null>(null);
  const tgtPos  = useRef<Float32Array | null>(null);
  const deformT = useRef(0);

  useEffect(() => {
    const loader = new STLLoader();
    loader.load(url, (g) => {
      g.computeVertexNormals();
      const box = new THREE.Box3().setFromBufferAttribute(g.attributes.position);
      setGeometry(g);
      onBboxUpdate?.(box);
    }, undefined, err => console.error(`[STL] ${name}:`, err));
  }, [url]);

  useEffect(() => {
    if (!geometry) return;
    origPos.current = new Float32Array((geometry.attributes.position as THREE.BufferAttribute).array);
  }, [geometry]);

  // Precompute deformed vertex positions
  useEffect(() => {
    if (!isSelected || !displacementField || !geometry || !origPos.current || !brainBounds) {
      if (!isSelected && origPos.current && geometry) {
        const pa = geometry.attributes.position as THREE.BufferAttribute;
        pa.array.set(origPos.current); pa.needsUpdate = true;
        geometry.computeVertexNormals();
        tgtPos.current = null; deformT.current = 0;
      }
      return;
    }
    const orig = origPos.current, n = orig.length / 3;
    const tgt = new Float32Array(n * 3);
    const SCALE = 80000;
    const bc = brainBounds.getCenter(new THREE.Vector3());
    const bs = brainBounds.getSize(new THREE.Vector3());
    const bm = Math.max(bs.x, bs.y, bs.z);
    for (let i = 0; i < n; i++) {
      const vx = orig[i*3], vy = orig[i*3+1], vz = orig[i*3+2];
      const [dx,dy,dz] = trilinearInterp(displacementField,
        bm > 0 ? (vx-bc.x)/(bm/2) : 0,
        bm > 0 ? (vy-bc.y)/(bm/2) : 0,
        bm > 0 ? (vz-bc.z)/(bm/2) : 0
      );
      tgt[i*3]=vx+dx*SCALE; tgt[i*3+1]=vy+dy*SCALE; tgt[i*3+2]=vz+dz*SCALE;
    }
    tgtPos.current = tgt; deformT.current = 0;
  }, [isSelected, displacementField, geometry, brainBounds]);

  useFrame(({ clock }, delta) => {
    if (!matRef.current) return;

    // X-ray mode: everything more translucent and uniform
    const baseOpacity = xrayMode ? 0.08 : 0.14;
    const selOpacity  = xrayMode ? 0.7  : 0.92;
    const hovOpacity  = xrayMode ? 0.3  : 0.45;

    if (isSelected) {
      matRef.current.uFresnelScale = 1.6 + Math.sin(clock.elapsedTime * 1.4) * 0.2;
      matRef.current.uOpacity = selOpacity;
      matRef.current.uSSSStrength = 0.7;
    } else if (isHovered) {
      matRef.current.uFresnelScale = 1.4;
      matRef.current.uOpacity = hovOpacity;
      matRef.current.uSSSStrength = 0.5;
    } else {
      matRef.current.uFresnelScale = 1.0;
      matRef.current.uOpacity = baseOpacity;
      matRef.current.uSSSStrength = 0.3;
    }

    // Deform animation
    if (isSelected && tgtPos.current && geometry && origPos.current) {
      const t = deformT.current;
      if (t < 1.0) {
        deformT.current = Math.min(t + delta / 1.5, 1.0);
        const s = t * t * (3 - 2 * t);
        const orig = origPos.current, tgt = tgtPos.current;
        const pa = geometry.attributes.position as THREE.BufferAttribute;
        for (let i = 0; i < orig.length / 3; i++) {
          pa.setXYZ(i,
            orig[i*3]  + (tgt[i*3]  - orig[i*3])  * s,
            orig[i*3+1]+ (tgt[i*3+1]-orig[i*3+1]) * s,
            orig[i*3+2]+ (tgt[i*3+2]-orig[i*3+2]) * s,
          );
        }
        pa.needsUpdate = true;
        geometry.computeVertexNormals();
      }
    }
  });

  if (!geometry) return null;

  // Soft pastel palette — unique per structure
  const hue = (index * 137.508) % 360;
  // Low saturation, low lightness interior — looks like deep silicone
  const baseHex = new THREE.Color().setHSL(hue / 360, 0.35, 0.07);
  // Rim: soft pastel (higher lightness, moderate saturation)
  const rimHex  = new THREE.Color().setHSL(hue / 360, 0.65, isHovered ? 0.72 : 0.58);
  // SSS: slightly warmer/lighter version of the hue
  const sssHex  = new THREE.Color().setHSL(((hue + 20) % 360) / 360, 0.5, 0.75);

  // Selected: soft teal-coral gradient feel
  const selBase = new THREE.Color(0x0d2030);
  const selRim  = new THREE.Color(0x5eead4);
  const selSss  = new THREE.Color(0x7dd3fc);

  return (
    <mesh
      geometry={geometry}
      onClick={e => { e.stopPropagation(); const p = e.point; onSelect({ x: p.x, y: p.y, z: p.z }); }}
      onPointerOver={e => { e.stopPropagation(); document.body.style.cursor = 'crosshair'; onHover(); }}
      onPointerOut={() => { document.body.style.cursor = 'default'; onUnhover(); }}
    >
      {/* @ts-ignore */}
      <fresnelMaterial
        ref={matRef}
        uBaseColor={isSelected ? selBase : baseHex}
        uRimColor={isSelected ? selRim : rimHex}
        uSSSColor={isSelected ? selSss : sssHex}
        uFresnelPower={isSelected ? 2.4 : isHovered ? 2.8 : 3.8}
        uFresnelScale={isSelected ? 1.6 : 1.0}
        uOpacity={isSelected ? 0.88 : 0.12}
        uSSSStrength={isSelected ? 0.7 : 0.3}
        transparent
        depthWrite={isSelected}
        side={THREE.DoubleSide}
      />
    </mesh>
  );
}

// ── Camera fitter ─────────────────────────────────────────────────────────────
function CameraFitter({ bounds }: { bounds: THREE.Box3 | null }) {
  const done = useRef(false);
  useFrame(({ camera }) => {
    if (!bounds || done.current) return;
    const center = bounds.getCenter(new THREE.Vector3());
    const size = bounds.getSize(new THREE.Vector3());
    const dist = Math.max(size.x, size.y, size.z) * 1.5 || 50;
    camera.position.set(center.x, center.y, center.z + dist);
    (camera as THREE.PerspectiveCamera).lookAt(center);
    (camera as THREE.PerspectiveCamera).updateProjectionMatrix();
    done.current = true;
  });
  return null;
}

// ── Intro rotation (3s, 45°) ──────────────────────────────────────────────────
function IntroRotator({ active }: { active: boolean }) {
  const { camera } = useThree();
  const elapsed = useRef(0);
  const done = useRef(false);
  useFrame((_, delta) => {
    if (!active || done.current) return;
    elapsed.current += delta;
    if (elapsed.current < 3.0) {
      const angle = (elapsed.current / 3.0) * (Math.PI / 4);
      const r = camera.position.length();
      camera.position.x = r * Math.sin(angle);
      camera.position.z = r * Math.cos(angle);
      camera.lookAt(0, 0, 0);
    } else { done.current = true; }
  });
  return null;
}

// ── Main export ───────────────────────────────────────────────────────────────
export const STLViewer: React.FC<STLViewerProps> = ({
  stlFiles, caseId, selectedStructure, onStructureSelect,
  onHoverChange, displacementField, brainBounds, xrayMode,
  noFlyZones = [], locked = false,
}) => {
  const [allBounds, setAllBounds] = useState<THREE.Box3 | null>(null);
  const [maxVisible, setMaxVisible] = useState(20);
  const [hoveredFile, setHoveredFile] = useState<string | null>(null);
  const [introActive, setIntroActive] = useState(true);

  const visibleFiles = stlFiles.slice(0, maxVisible);

  useEffect(() => {
    if (maxVisible < stlFiles.length) {
      const t = setTimeout(() => setMaxVisible(v => Math.min(v + 10, stlFiles.length)), 500);
      return () => clearTimeout(t);
    }
  }, [maxVisible, stlFiles.length]);

  useEffect(() => {
    const t = setTimeout(() => setIntroActive(false), 4000);
    return () => clearTimeout(t);
  }, []);

  const handleBboxUpdate = useCallback((bbox: THREE.Box3) => {
    setAllBounds(prev => {
      if (!prev) return bbox.clone();
      const c = prev.clone();
      c.min.x = Math.min(c.min.x, bbox.min.x); c.min.y = Math.min(c.min.y, bbox.min.y); c.min.z = Math.min(c.min.z, bbox.min.z);
      c.max.x = Math.max(c.max.x, bbox.max.x); c.max.y = Math.max(c.max.y, bbox.max.y); c.max.z = Math.max(c.max.z, bbox.max.z);
      return c;
    });
  }, []);

  const orbitTarget = useMemo(
    () => allBounds?.getCenter(new THREE.Vector3()).toArray() ?? [0, 0, 0],
    [allBounds]
  );

  const handleHover = useCallback((filename: string, name: string) => {
    setHoveredFile(filename);
    onHoverChange?.(name);
  }, [onHoverChange]);

  const handleUnhover = useCallback((filename: string) => {
    setHoveredFile(v => v === filename ? null : v);
    onHoverChange?.(null);
  }, [onHoverChange]);

  const API_BASE = (import.meta.env.VITE_API_BASE_URL || 'http://localhost:8001/api').replace('/api', '');

  return (
    <div style={{ width: '100%', height: '100%', position: 'relative' }}>
      <Canvas
        camera={{ position: [0, 0, 100], fov: 50 }}
        onCreated={({ scene }) => { scene.background = new THREE.Color(0x080808); }}
        gl={{ antialias: true, alpha: false }}
      >
        <fog attach="fog" args={['#080808', 120, 600]} />
        <ambientLight intensity={xrayMode ? 0.04 : 0.08} />
        <pointLight position={[0, 80, 60]} intensity={xrayMode ? 0.2 : 0.3} color="#001a2a" />

        <CameraFitter bounds={allBounds} />
        <IntroRotator active={introActive} />

        {visibleFiles.map((f, i) => (
          <STLMesh
            key={f.filename}
            url={`${API_BASE}/api/stl/${caseId}/${f.filename}`}
            name={f.name}
            isSelected={selectedStructure === f.filename}
            isHovered={hoveredFile === f.filename}
            onSelect={coords => onStructureSelect(f, coords)}
            onHover={() => handleHover(f.filename, f.name)}
            onUnhover={() => handleUnhover(f.filename)}
            index={i}
            onBboxUpdate={handleBboxUpdate}
            displacementField={selectedStructure === f.filename ? displacementField : null}
            brainBounds={brainBounds ?? allBounds}
            xrayMode={xrayMode}
          />
        ))}

        {/* No-fly zone spheres */}
        {allBounds && (
          <NoFlyZoneOverlay
            zones={noFlyZones}
            visible={noFlyZones.length > 0}
            brainBounds={allBounds}
          />
        )}

        <OrbitControls
          enablePan enableZoom enableRotate
          minDistance={10} maxDistance={500}
          target={orbitTarget as [number, number, number]}
        />

        {/* Soft organic bloom — wide and subtle, not sharp */}
        <EffectComposer>
          <Bloom
            luminanceThreshold={0.5}
            luminanceSmoothing={0.9}
            intensity={0.8}
            kernelSize={KernelSize.HUGE}
            blendFunction={BlendFunction.SCREEN}
          />
        </EffectComposer>
      </Canvas>

      {/* Structure count */}
      {maxVisible < stlFiles.length && (
        <div style={{
          position: 'absolute', top: 8, right: 8,
          fontFamily: 'var(--font-mono)', fontSize: 10,
          color: 'var(--text-dim)',
        }}>
          {maxVisible}/{stlFiles.length} loaded
        </div>
      )}
    </div>
  );
};

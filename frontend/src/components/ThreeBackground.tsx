import { useState, useRef } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { Points, PointMaterial } from "@react-three/drei";
import * as random from "maath/random/dist/maath-random.esm";
import type { Points as ThreePoints } from "three"; // Import correct type

function StarField(props: any) {
  // ✅ FIX: Use specific type instead of <any>
  const ref = useRef<ThreePoints>(null);

  // Create 5000 random points in a sphere
  // ✅ FIX: Ensure Float32Array is valid
  const [sphere] = useState(() => {
    const data = new Float32Array(5000);
    return random.inSphere(data, { radius: 1.5 }) as Float32Array; 
  });

  useFrame((state, delta) => {
    // Rotate the entire starfield slowly
    if (ref.current) {
      ref.current.rotation.x -= delta / 10;
      ref.current.rotation.y -= delta / 15;
    }
  });

  return (
    <group rotation={[0, 0, Math.PI / 4]}>
      <Points ref={ref} positions={sphere} stride={3} frustumCulled={false} {...props}>
        <PointMaterial
          transparent
          color="#06b6d4" // Cyan Neon Color
          size={0.003}
          sizeAttenuation={true}
          depthWrite={false}
          blending={2} // Additive blending for glow effect
        />
      </Points>
    </group>
  );
}

const ThreeBackground = () => {
  return (
    <div className="absolute inset-0 -z-10 bg-black pointer-events-none">
      <Canvas camera={{ position: [0, 0, 1] }}>
        <StarField />
      </Canvas>
    </div>
  );
};

export default ThreeBackground;
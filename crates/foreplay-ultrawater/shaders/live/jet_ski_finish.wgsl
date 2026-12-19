// Generated from Ultra Water (MIT, (c) 2026 Humpalumps) src/scene/jetSkiFinish.js JET_SKI_FINISH_WGSL
// by tools/extract-shaders.mjs. Do not edit by hand: change the generator or port the change.
const VISOR_CURVATURE: f32 = 8.32; // inverse bend radius in metres

struct JetFinish {
  base: vec3f,
  normal: vec3f,
  rough: f32,
  metal: f32,
  coat: f32,
  dielectric: f32,
  sheen: f32,
};

// Integrate a narrow seam over the pixel footprint. At a distance even
// the centre of a subpixel groove covers only a fraction of the sample.
fn seamCoverage(d: f32, radius: f32, halfPixel: f32) -> f32 {
  return max(0.0, min(halfPixel, d + radius) - max(-halfPixel, d - radius)) / (2.0 * halfPixel);
}

fn jetSkiFinish(i: TerOut, Ng: vec3f) -> JetFinish {
  let p = i.jetLocal;
  let fabric = i.paint.r < 0.0;
  var base = abs(i.paint);
  // These colour ranges remain disjoint after the visibility bake. In
  // particular, a deep orange panel in shadow must never turn into steel.
  let glass = base.b - base.g > 0.009 && base.r < 0.05;
  let steel = base.r > 0.10 && base.r < 0.33 && base.b > base.g && base.g > base.r;
  let paint = !fabric && !steel && base.r > 0.20;
  let cloth = fabric && !steel;

  // Keep creases and finish variation attached to the rigid assembly even
  // as it rolls. Both scales use the existing mip-filtered grain channel.
  let uv = vec2f(p.x + 0.61 * p.y, p.z - 0.83 * p.y);
  let detail = textureSample(sandTex, linRepSmp, uv * 0.67, 0);
  let grain = detail.b - 0.51;
  let damp = smoothstep(0.35, 0.66, detail.a);
  let folds = textureSample(sandTex, linRepSmp, uv * vec2f(0.12, 0.26), 0).b - 0.51;
  let knees = (1.0 - smoothstep(0.063, 0.123, abs(p.y - 0.54))) *
              (1.0 - smoothstep(0.046, 0.106, abs(p.z)));
  let elbow = (1.0 - smoothstep(0.044, 0.133, abs(p.y - 0.96))) *
              (1.0 - smoothstep(0.06, 0.17, abs(p.z - 0.07))) * smoothstep(0.19, 0.28, abs(p.x));
  let tension = max(knees, elbow);
  // Compression ribs on the outside of each knee. Warp the ridges at
  // the edges of the pad, and fade the pitch before it becomes subpixel.
  let patella = p.y + 1.3 * (abs(p.x) - 0.26) * (abs(p.x) - 0.26) - 0.19 * p.z;
  let rib = (0.5 + 0.5 * cos(TWO_PI * 27.0 * patella)) * knees *
            (1.0 - smoothstep(0.23, 0.53, fwidth(patella) * 27.0));
  // Broad ripstop reinforcement on the rescue vest and the denser knit
  // underneath. Fade each thread direction separately before Nyquist.
  // The base roughness carries the fibres too fine for the camera.
  let glove = smoothstep(0.318, 0.348, p.z);
  let boots = 1.0 - smoothstep(0.284, 0.312, p.y);
  let grip = max(glove, boots);
  let bib = smoothstep(0.88, 0.96, p.y) * (1.0 - smoothstep(0.18, 0.225, abs(p.x)));
  let panel = bib * smoothstep(0.13, 0.25, base.r - base.g);
  let yarn = vec2f(p.x + 0.53 * p.z + 0.18 * p.y, p.y - 0.21 * p.x - 0.46 * p.z) *
             select(vec2f(210.0, 260.0), vec2f(73.0, 81.0), base.r > 0.20);
  let threadWeight = 1.0 - smoothstep(vec2f(0.21), vec2f(0.49), fwidth(yarn));
  let weave = 0.5 * dot(cos(TWO_PI * yarn), threadWeight);
  // Two compressed channels across the foam inserts. Their pitch follows
  // the forward lean of the vest, interrupted by its webbing and zip.
  let channel = abs(p.y + 0.27 * p.z + 0.54 * p.x * p.x - 1.046) - 0.043;
  let quilt = panel * seamCoverage(channel, 0.003, max(0.0005, 0.55 * fwidth(channel)));
  let crease = (0.5 + 0.5 * cos(182.0 * (p.z + 0.61 * p.y))) * elbow *
               (1.0 - smoothstep(0.22, 0.48, 29.0 * fwidth(p.z + 0.61 * p.y)));
  
  let sleeve = smoothstep(.19,.28,abs(p.x))*(1.-grip) *
               smoothstep(.84,.93,p.y)*(1.-smoothstep(1.08,1.16,p.y));
  let foldCoord = 12.8*(p.z+.43*p.y-.62*abs(p.x))+.43*folds;
  let pleat = (.5+.5*cos(TWO_PI*foldCoord)) * sleeve *
              (1.-smoothstep(.18,.5,fwidth(foldCoord)));
  let tuck = pleat*pleat;
  let needles = panel*seamCoverage(abs(channel)-.006,.0011,max(.0005,.55*fwidth(channel)));
  let thread = 107.*(p.x-.52*p.z);
  let seam = needles*(.68+.32*cos(TWO_PI*thread)*(1.-smoothstep(.18,.48,fwidth(thread))));
  let clothHeight = .00064*seam-.0036*tuck + folds * (0.0028 + 0.004 * tension) + grain * 0.00067 + 0.0017 * rib
                  + 0.00019 * weave - 0.0015 * quilt - 0.0019 * crease;

  // Recessed seal around the service hatch. The spline runs up the two
  // painted shoulders, turns under the latch and closes across the bow.
  let dz = p.z - 0.72;
  let shoulder = abs(p.x) - (0.291 - dz * (0.045 + 0.22 * dz));
  let lip = max(p.z + 2.25 * p.x * p.x - 1.449, 0.65 + 1.15 * p.x * p.x - p.z);
  let arc = max(0.052 - abs(shoulder - lip), 0.0);
  let edge = max(shoulder, lip) + arc * arc / 0.208;
  let aa = max(0.0005, 0.55 * fwidth(edge));
  let deck = smoothstep(0.699, 0.729, p.y + 0.406 * dz);
  let seal = deck * seamCoverage(edge, 0.004, aa);
  
  let ridge = deck * seamCoverage(edge - 0.007, 0.002, aa);
  let inlay = deck*seamCoverage(edge+.016,.0034,aa);
  let salt = deck*seamCoverage(edge-.012,.005,aa)*smoothstep(-.15,.18,folds+grain);
  // Dark moulded twill on the intake ramps and the central deck pad.
  // Filter both directions to keep the weave stable as the ski banks.
  let tow = vec2f(p.x+.83*p.z,p.x-.83*p.z)*63.;
  let fibre = cos(TWO_PI*tow)*(1.-smoothstep(vec2f(.17),vec2f(.48),fwidth(tow)));
  let intake = deck*smoothstep(.72,.88,p.z)*(1.-smoothstep(1.31,1.43,p.z));

  // Moulded, non-slip decking. The channels follow the cross-bars instead
  // of the world horizon. A small welt surrounds the pillion's vinyl pad.
  let board = smoothstep(0.087, 0.116, p.y) * (1.0 - smoothstep(0.166, 0.19, p.y)) *
              (1.0 - smoothstep(0.03, 0.14, p.z)) * smoothstep(0.6, 0.9, Ng.y);
  let mat = vec2f(p.x + 0.62 * p.z, p.x - 0.62 * p.z) * 26.0;
  let lines = (0.5 + 0.5 * cos(TWO_PI * mat)) * (1.0 - smoothstep(vec2f(0.2), vec2f(0.5), fwidth(mat)));
  let valley = max(lines.x * lines.x, lines.y * lines.y);
  let tread = board * valley * valley;
  let pad = abs(p.x) + 1.64 * (p.z + 0.81) * (p.z + 0.81) - 0.123;
  let top = smoothstep(0.53, 0.59, p.y) * (1.0 - smoothstep(0.71, 0.73, p.y));
  let padAA = max(0.0005, 0.55 * fwidth(pad));
  let welt = top * seamCoverage(pad, 0.003, padAA);
  let stitch = top * seamCoverage(pad + 0.008, 0.0013, padAA);
  let vinyl = top * (1.0 - smoothstep(-0.005, 0.005, pad));
  let saddle = top * (1.0 - smoothstep(0.14, 0.22, p.z)) *
               (1.0 - smoothstep(0.20, 0.23, abs(p.x)));

  let wet = 1.0 - smoothstep(0.075, 0.41, min(i.wPos.y, p.y + 0.12) + 0.12 * folds);
  let pixel = fwidth(p.y);
  var relief = 0.0;
  var slope = 1.0;
  var rough = 0.50 - 0.21 * wet + 0.18 * grain;
  var coat = 0.54 * wet;
  var metal = 0.0;
  var dielectric = 0.04;
  var sheen = 0.0;
  if (glass) {
    // Tinted, mirrored film above a dark backing. Preserve the visor's
    // continuous tint and let the moving reflected sky provide its detail.
    if (p.y > 1.22) {
      // The visor bows in both directions. Its horizontal sweep comes
      // from the rings. Give the vertical section a 12 cm bend radius so
      // the brow catches sky and the lower rim reflects the sea.
      relief = p.y + 0.053 * (p.z - 0.10) - 1.342;
      slope = -VISOR_CURVATURE * relief;
    }
    let brow = smoothstep(1.363, 1.398, p.y + 0.044 * (p.z - 0.16));
    base = mix(base, vec3f(0.052, 0.127, 0.168), 0.58) * (1.0 - 0.52 * brow);
    
    let guard = smoothstep(1.21,1.27,p.y);
    let foot = smoothstep(1.304,1.323,p.y+.22*p.x*p.x);
    let tint = mix(vec3f(.008,.016,.019),vec3f(.048,.107,.128),guard*foot);
    base = mix(base,tint,.61) * (1.-.32*brow);
    metal = .69 + .17*guard;
    rough = 0.079 + min(0.11, 2.5 * pixel);
    coat = 0.0;
  } else if (steel) {
    base *= 1.56;
    metal = 0.94;
    rough = 0.24;
  } else if (cloth) {
    // The neoprene darkens where compressed. Raised, damp folds retain
    // a wide low-energy lobe instead of the narrow shine of the helmet.
    relief = (0.78 - 0.50 * grip) * clothHeight;
    base *= (0.95 + 0.51 * folds + 0.27 * grain + 0.12 * weave - 0.13 * damp) *
            (1.0 - 0.12 * tension - 0.24 * rib - 0.18 * crease - 0.46 * quilt);
    // Matte nylon and damp neoprene have a fibre sheen at grazing angles.
    // Coated fingers and boot soles pick up a tighter, neutral reflection.
    
    base = base * (1.-.31*tuck) + vec3f(.24,.125,.058)*seam;
    rough = mix(0.79 + 0.064 * panel - 0.07 * tension, 0.53, grip)
          + 0.13 * folds - 0.076 * damp + 0.043 * weave;
    dielectric = mix(0.015, 0.032, grip);
    sheen = (0.037 + 0.028 * panel) * (1.0 - grip) * (1.0 - 0.48 * damp);
    coat = 0.0;
  } else if (paint) {
    // Pigment under the clear finish. Retain the light ceramic stripes
    // while moving the broad hot orange panels away from tone-map clipping.
    let vermilion = smoothstep(0.11, 0.34, base.r - base.g);
    base *= mix(vec3f(0.69, 0.72, 0.74), vec3f(0.57, 0.53, 0.51), vermilion);
    
    let enamel = vermilion*inlay;
    base *= 1. + .18*folds + .33*ridge;
    base = mix(base,vec3f(.68,.62,.51),.74*enamel+.12*salt);
    base = mix(base, vec3f(0.009, 0.012, 0.014), 0.91 * seal);
    // A rounded bevel with a continuous slope at both ends. Widen its
    // profile on distant surfaces while preserving the depth of the seal.
    let radius = 0.008 + aa;
    let x = edge / radius;
    let profile = max(0.0, 1.0 - x * x);
    relief = edge;
    slope = 0.0056 * deck * x * profile * profile / radius;
    // Pearl graphics are satin under the same clear lacquer. A broken
    // film of spray makes only the damp orange shoulders mirror-smooth.
    let spray = damp * (1.0 - smoothstep(0.35, 0.92, p.y));
    rough = 0.305 - 0.066 * vermilion + 0.105 * folds + 0.076 * grain + 0.32 * seal - 0.067 * spray;
    coat = (0.62 + 0.19 * vermilion + 0.18 * spray) * (1.0 - 0.95 * seal);
    
    rough += .09*salt + .034*enamel;
    dielectric = 0.034;
  } else {
    relief = 0.00068 * grain - 0.00123 * tread - 0.00176 * welt;
    base *= (1.0 + 0.31 * folds + 0.22 * grain) * (1.0 - 0.49 * tread - 0.66 * welt + 0.21 * vinyl);
    
    base += vec3f(.067,.048,.038)*stitch;
    base *= 1.+intake*(.17+.45*fibre.x*fibre.y);
    rough = mix(rough,.29+.073*(fibre.x-fibre.y)+.09*folds,intake);
    rough = mix(rough, 0.65 + 0.18 * grain + 0.082 * tread, board);
    rough = mix(rough, 0.57 + 0.15 * grain - 0.066 * vinyl - 0.046 * damp, saddle);
    dielectric = mix(0.026, 0.036, wet);
    coat *= (1.0 - 0.84 * max(board, saddle));
  }
  // Differentiate the local coordinate, then apply the analytic slope
  // at *this* pixel. Differencing a curved height directly quantises the
  // visor and paint highlights into two-pixel steps while banking.
  let dx = dpdxFine(i.wPos);
  let u = cross(dpdyFine(i.wPos), Ng);
  let v = cross(Ng, dx);
  let det = dot(dx, u);
  let filmUV = vec2f(p.z-.48*p.x, p.y+.47*p.x+.08*p.z);
  let uvx = dpdxFine(filmUV);
  let uvy = dpdyFine(filmUV);
  let beadUV = filmUV*42.+vec2f(.36,-.27)*folds;
  let cell = floor(beadUV);
  var hsh = fract(vec3f(cell.xyx)*vec3f(.1031,.1030,.0973));
  hsh += dot(hsh, hsh.yzx+33.33);
  let rng = fract((hsh.xxy+hsh.yzz)*hsh.zyx);
  let offset = (fract(beadUV)-.5-(rng.xy-.5)*.62)*vec2f(1.,.83);
  let extent = .035 + .114*rng.z*rng.z;
  let footprint = max(length(uvx),length(uvy))*42.;
  let cap = 1.-smoothstep(.25,1.,dot(offset,offset)/(extent*extent));
  let beads = cap*(1.-smoothstep(.108,.39,footprint))*smoothstep(.16,.54,rng.z+.38*grain)*
              select(.0,1.,glass||paint||(!fabric&&p.y<.165));
  
  let orangePeel = select(.0,.038,paint)*(.81+.58*damp)*(1.-seal);
  let filmGrad = -.91*beads/extent*offset + orangePeel*(detail.rg-.5);
  let streak = smoothstep(-.066,.115,grain+.23*folds);
  if (cloth) {
    let soaked = (.14+.46*damp+.22*streak)*(.31+.69*max(wet,grip));
    rough -= .18*soaked;
    base *= 1.-.29*soaked;
    sheen *= 1.-.63*soaked;
  } else {
    let film = clamp(.11+.57*wet+.31*streak,0.,1.);
    base *= 1.-film*(.044+.081*streak);
    coat = mix(coat,1.,max(beads,.39*film*(1.-saddle)));
    rough = max(.075,rough-.075*film-.13*beads);
  }
  let ripples = dot(filmGrad,uvx)*u + dot(filmGrad,uvy)*v;
  let change = sign(det)*ripples + (dpdxFine(relief) * u + dpdyFine(relief) * v) * sign(det) * slope;
  let N = normalize(Ng - change / max(max(abs(det), 1e-10), 1.18 * length(change)));
  return JetFinish(base * (1.0 - 0.29 * wet), N, rough, metal, coat, dielectric, sheen);
}

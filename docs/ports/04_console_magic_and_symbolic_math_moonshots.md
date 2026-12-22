# Project TMEM-Zero: Console Black-Magic, AI Symbolic Math & Deep Applied-Math Moonshots (`M-001–M-116`)

> **Companion Blueprint to:** [03_300_gaps_and_moonshots_roadmap.md](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/03_300_gaps_and_moonshots_roadmap.md)  
> **Builds Beyond Gen-1 Baselines:** [console_magic.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/console_magic.rs) (`value_noise_3d` FBM, `OctahedralImpostorAtlas`, `u8` `PaletteIndexedMaterialTable`, 2×2 `CheckerboardTemporalScheduler`) & [ntc.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/ntc.rs) (`12,576 B` `.fntc` `16->64->64->16` FP16 MLP)  
> **Target Output File:** `/Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/04_console_magic_and_symbolic_math_moonshots.md`  
> **License Boundary:** Runtime math kernels (`MPL-2.0`); offline AI distillers, symbolic regressors, bakers, and verifiers (`GPL-3.0-only`).

---

## Executive Thesis: "Memory Bandwidth Is Physics-Limited; Better Math Is Free"

On modern silicon (Apple M-series unified memory, NVIDIA/AMD desktop GPUs, Steam Deck RDNA2, WebGPU mobile), the gap between **arithmetic throughput** and **DRAM memory bandwidth** has widened into a cliff: fetching one 64-byte cache line from off-chip VRAM/DRAM costs roughly **100×–400×** more energy and latency than executing a fused multiply-add (`FMA`) inside registers, while GPUs provide `20–60+ FLOPs/byte` of arithmetic intensity headroom before ALU units saturate.

Foreplay's Gen-1 modules proved the direction:
- [console_magic.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/console_magic.rs) introduced 3-tier distance LOD (`Tier0NeuralFntc` -> `Tier1AnalyticAluPbr` -> `Tier2VertexShColor`), `OctahedralImpostorAtlas` (`10,000 -> 2` triangles), 256-entry `u8` material palettes, and 4-frame checkerboard shading.
- [ntc.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/ntc.rs) and [neural_microframe.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/neural_microframe.rs) packed 13-channel PBR textures into a `12,576 B` (`12.28 KiB`) FP16 MLP inside `var<workgroup>`.
- [vram_lean.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/vram_lean.rs) packed vertices from `48 B` down to `12 B` `QuantizedMeshletVertex` and aliased frame-graph heaps.

**Now we leap two orders of magnitude further.** Gen-1 still leaves massive headroom on the table: `value_noise_3d` FBM is generic rather than fit to real materials; `12.28 KiB` MLPs still burn `~6,288` MACs per texel without analytical derivatives; `Mat4` transforms burn `64 B`; Rapier/XPBD still iterates scalar constraints; standard 3DGS burns `248 B/splat`; and mesh index buffers still carry uncompressed `u16/u32` triplets.

This blueprint fuses **two revolutions**:
1. **Offline AI Symbolic & Structural Distillation:** Use heavy GPU/CPU optimization, evolutionary symbolic regression, Kolmogorov-Arnold Networks (`KAN`), Neural Koopman spectral operators, Tensor-Train (`TT`) decomposition, and inverse-procedural synthesis **offline at cook time**, shipping **`64 B–2.4 KiB` pure algebraic formulas** at runtime.
2. **N64 / PS1 / PS2 / Saturn / Dreamcast / Demoscene Hardware Isomorphism:** Classic console wizards (Factor 5, Rare, Nintendo EAD, PowerVR/Dreamcast, `.kkrieger` 64k coders) treated `4 KB` TMEM / `16 KB` VU1 scratchpad / tile registers as an isolated universe where **math generates reality in-flight**. On modern GPUs, `var<workgroup>` (`16–32 KiB`) and subgroup warp registers *are* N64 TMEM and PS2 VU1 reborn with 50,000× more FLOPs.

### Order-of-Magnitude Leverage Scorecard (Gen-1 Baseline vs. Project TMEM-Zero)

| Subsystem | Industry AAA / Gen-1 Baseline | TMEM-Zero Mathematical Replacement | Footprint / Bandwidth Compression | Runtime Speedup Target | Target Foreplay Crate(s) |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **PBR Materials (13-ch 4K)** | `64 MB` BC7 / `12.28 KiB` `.fntc` MLP | `PySR` Symbolic FMA (`192 B`) / Chebyshev-KAN (`2.4 KiB`) / N64 Interference (`1 KiB`) | **`5×–330,000×`** | **`4×–12×` ALU** (`0` DRAM) | `foreplay-render`, `foreplay-export` |
| **Lighting & Glossy GI** | Screen/HW Ray Tracing + 64 MB Cubemaps | Closed-Form Spherical Gaussians (`12 B/lobe`) + `LTC` + `ZH3` Probes | **`100×–1,000×`** | **`8×–40×`** (`0` rays) | `foreplay-render` |
| **Mesh Topology & Geometry** | `48 B/vert` + `12 B/tri` (`60 B`+) | `Edgebreaker` (`1.8 bits/tri`) + Parallelogram (`3 B/vert`) + `VU1` Workgroup Splines | **`15×–50×`** | **`4×–10×`** (`0` VBO reads) | `foreplay-polyamour`, `foreplay-render` |
| **3D Gaussian Splats** | `248 B/splat` `.ply` (`5M = 1.24 GB`) | `14 B` Quantized Splats + Fibonacci Normals + `YCoCg-R` | **`17.7×`** | **`3×–6×`** | `foreplay-render` |
| **Soft-Body / Destruction / Audio** | `50k`-tet FEM + `20 GB` `.wav` Foley | Unified `16`-Mode Eigenbasis ($K\Phi = M\Phi\Lambda$) + `Klank` Modal + Koopman $e^{\Lambda t}$ | **`3,000×` DoF** / **`10,000×` audio** | **`20×–200×`** | `foreplay-physics`, `foreplay-audio` |
| **Rigid Motion & Physics Step** | `64 B` `Mat4` + `240 Hz` Substeps | `32 B` `PGA` 8-Float Motors + Symplectic Yoshida-4 / Exact Cubic TOI (`15–30 Hz`) | **`2×`** | **`8×–20×`** | `foreplay-core`, `foreplay-physics` |
| **Measured 6D BTF / Fluids** | `12 GB` BTF / `800 MB` VDB | Tensor-Train (`TT`) Rank-`r` Cores (`< 120 KB`) / Workgroup Stockham FFT (`16 KiB`) | **`20,000×–100,000×`** | **`15×–50×`** | `foreplay-render`, `foreplay-physics` |

---

## Part I (`M-001–M-028`): AI-Distilled Symbolic Math & Formula Compilation

> **Core Paradigm:** *"Train Neural Offline, Ship `64`-Byte Pure Equations at Runtime."* Heavy neural networks and search algorithms run strictly in `foreplay-export` / `foreplay-math-lab` during cooking; the shipping `MPL-2.0` runtime receives branchless FMA polynomials, Chebyshev recurrences, spectral operators, and tensor cores with **exact analytical derivatives**.

### 1.1 Symbolic Regression & Algebraic Compiler Passes (`M-001–M-007`)

- **`M-001` — Symbolic Texture Distillation (`PySR` / Genetic Programming -> `< 32`-ALU WGSL FMA)** (`foreplay-export`, `foreplay-render` · `GPL-3.0-only` / `MPL-2.0`)
  - *Math Formulation:* Fit target PBR channel $Y(u,v)$ over periodic toroidal coordinates $\mathbf{x} = [\sin(2\pi u), \cos(2\pi u), \sin(2\pi v), \cos(2\pi v), \eta_{\text{hash}}(u,v)]$ using symbolic search minimizing $\mathcal{L} = \|Y - \hat{f}(\mathbf{x})\|_2^2 + \lambda_{\text{alu}} \cdot \text{Cost}(\hat{f})$, where $\hat{f}$ uses only $\{+, -, \times, \text{fma}, \text{rcp}, \sin_{\text{poly}}, \text{smoothstep}\}$.
  - *Concrete Gain:* Replaces a `4096×4096` BC7 material pack (`64 MB`) or a `12,576 B` `.fntc` MLP with **`64–192 B` of pure WGSL arithmetic** (**`65×–200×` smaller than `.fntc`, `330,000×` smaller than BC7**), achieving `0` VRAM texture fetches and deterministic analytical mip filtering via dual-number autodiff $(f, \nabla f)$.

- **`M-002` — Closed-Form Symbolic BRDF Discovery (`Substrate` Slab Collapser)** (`foreplay-export`, `foreplay-render::megalights_substrate` · `GPL-3.0-only` / `MPL-2.0`)
  - *Math Formulation:* Distill multi-layer measured MERL BRDFs or deep `Substrate` clearcoat/fuzz/iridescence stacks into a single Padé rational form over Rusinkiewicz half-angle invariants $(\mu_h, \mu_d, \phi_d)$:
    $$f_r(\mu_h, \mu_d, \phi_d) = \frac{c_0 + c_1 \mu_h^2 + c_2 \mu_d^2 + c_3 \cos(2\phi_d)}{1 + d_1(1 - \mu_h)^2 + d_2 \mu_d^4} \cdot \left(1 - \text{EnergyLeak}(\mu_o)\right)$$
  - *Concrete Gain:* Evaluates multi-bounce directional cloth/car-paint/skin scattering in **`18` FMAs** instead of multi-lobe branching loops, with `Z3`/interval verification proving energy conservation $\int_{\Omega} f_r \cos\theta_i\, d\omega_i \le 1$ across all roughness values.

- **`M-003` — E-Graph (`egg`) Equality Saturation & Chebyshev-Recurrence Compiler for WGSL** (`foreplay-render::bobbin_jit`, `foreplay-export` · `MPL-2.0` / `GPL-3.0-only`)
  - *Math Formulation:* Apply equality saturation (`egg`) rewrite rules to symbolic expressions before emission: convert multi-angle harmonics $\cos(k\theta)$ into Clenshaw's recurrence $T_k(c) = 2c T_{k-1}(c) - T_{k-2}(c)$ where $c = \cos\theta$, factor nested sums into Horner form $\sum a_k x^k = a_0 + x(a_1 + x(\dots))$, and fold division pairs into `rcp` + Newton step.
  - *Concrete Gain:* Cuts SFU transcendental instructions (`sin/cos/pow/div`) by **`70%–90%`**, mapping distilled formulas straight onto full-rate vector FMA pipelines.

- **`M-004` — Neural-Guided Symbolic SDF Discovery for Hero Props & Ruins** (`foreplay-polyamour`, `foreplay-export` · `MPL-2.0` / `GPL-3.0-only`)
  - *Math Formulation:* Train an auxiliary `SIREN` SDF $S_\theta(\mathbf{p})$ on a scanned mesh, extract zero-isosurface curvature clusters, and run symbolic R-function CSG regression over oriented superquadrics $q(\mathbf{p}) = \left(|x/a|^{p_1} + |y/b|^{p_2} + |z/c|^{p_3}\right)^{1/p_4} - 1$ joined by polynomial smooth-min:
    $$s_{\min}(a,b;k) = \min(a,b) - \frac{\max(k - |a - b|, 0)^2}{4k}$$
  - *Concrete Gain:* Collapses a 500,000-triangle architectural pillar or cliff formation (`~24 MB` mesh) into **`< 1 KB` of analytical SDF equations**, enabling infinite zoom detail and single-step ray-marched shadows/collisions.

- **`M-005` — Symbolic Physics Surrogates (Pacejka Tires, Aerodynamic Polars, Cloth Bending)** (`foreplay-physics`, `foreplay-harness` · `MPL-2.0` / `GPL-3.0-only`)
  - *Math Formulation:* Distill offline high-resolution tire/CFD/FEM sweeps $(F_x, F_y, C_L, C_D)$ over slip ratio $\kappa$, slip angle $\alpha$, Mach/Reynolds numbers into compact trigonometric-rational polynomials:
    $$F_y(\alpha, F_z) = F_z \cdot \frac{a_1 \alpha + a_2 \alpha^3}{1 + b_1 \alpha^2 + b_2 \alpha^4} \cdot \left(1 - c_1 \frac{F_z}{F_{z0}}\right)$$
  - *Concrete Gain:* Replaces 200-iteration FEM tire patches and lookup tables in `vehicle.rs` / `aerial_armor.rs` with **`12`-FMA SIMD-8 vectorized kernels** running `10,000` physics rollouts (`prover_10kx.rs`) in `< 1 ms`.

- **`M-006` — Closed-Form Symbolic Atmosphere, Aerial Perspective & Underwater Caustics** (`foreplay-render::celestial`, `foreplay-render::water` · `MPL-2.0`)
  - *Math Formulation:* Regress optical depth $\tau(r, \mu)$ and multi-scatter in-scattering $L_{\text{sky}}(\theta_s, \theta_v, \gamma)$ from Bruneton's 4D radiative transfer solver onto low-degree rational exponentials in $\mu = \cos\theta_v$ and $\mu_s = \cos\theta_s$:
    $$T(\mu, h) \approx \exp\!\left(-\frac{H_{\text{scale}} e^{-h/H_{\text{scale}}}}{\sqrt{\mu^2 + \epsilon_{\text{limb}}} + c_1 |\mu| + c_2}\right)$$
  - *Concrete Gain:* Eliminates 3D aerial-perspective and 2D sky-view LUT render passes (`0` texture binds, `0` VRAM), matching physical path-traced skies within $\Delta E_{2000} < 0.8$ in **`24` ALU ops/pixel**.

- **`M-007` — Analytical Fourier-Hermite Gait Equations (`Zero-Keyframe Crowd Locomotion`)** (`foreplay-core::locomotion_crafter`, `foreplay-assets` · `MPL-2.0`)
  - *Math Formulation:* Express joint angle $\theta_j$ as a phase-locked $M=3$ Fourier harmonic modulated by velocity $v$ and terrain grade $g$:
    $$\theta_j(\phi, v, g) = a_{j,0}(v,g) + \sum_{m=1}^{3} \left[a_{j,m}(v,g)\cos(m\phi) + b_{j,m}(v,g)\sin(m\phi)\right]$$
    where $a_{j,m}(v,g), b_{j,m}(v,g)$ are degree-2 bivariate polynomials in $(v, g)$.
  - *Concrete Gain:* Compresses megabytes of walk/jog/sprint/slope animation clips for 50,000 `MassEntity` pedestrians down to **`448 B` per skeleton archetype**, evaluated branchlessly across 8 NPCs at once in AVX2/NEON (`simd_multiverse_cow.rs`).

---

### 1.2 Kolmogorov-Arnold Networks (`KAN`) & Chebyshev-Spline Basis (`M-008–M-014`)

> **Why KAN Beats MLPs for Graphics & Audio:** A dense `.fntc` MLP (`16->64->64->16`) wastes `6,144` weights on fixed linear dot-products followed by crude `ReLU` kinks (which ruin surface normals!). A **Chebyshev-KAN** places learnable smooth orthogonal polynomial splines *on the edges*, slashing parameter count by `10×–50×` while yielding **exact $C^\infty$ analytical derivatives**!

- **`M-008` — Chebyshev-KAN Material Codec (`.fntc-v2`: `2.4 KiB` Footprint + Exact Analytical Bump Normals)** (`foreplay-render::ntc`, `foreplay-export` · `MPL-2.0` / `GPL-3.0-only`)
  - *Math Formulation:* Replace `.fntc` V1's `12,576 B` MLP with a 2-layer Chebyshev-KAN (`[6 -> 8 -> 13]` with periodic positional inputs $[\sin 2\pi u, \cos 2\pi u, \sin 2\pi v, \cos 2\pi v, \text{lod}, \text{wear}]$). Each edge $(i \to j)$ evaluates degree-$D=4$ Chebyshev polynomials via Clenshaw's backward recurrence:
    $$\phi_{ij}(x) = \sum_{k=0}^{4} c_{ijk} T_k(x), \quad b_k = 2x b_{k+1} - b_{k+2} + c_{ijk}$$
    Simultaneously accumulate the exact surface normal from Chebyshev 2nd-kind derivatives $T'_k(x) = k U_{k-1}(x)$:
    $$\frac{\partial h}{\partial u} = \sum_{m} \frac{\partial h}{\partial z_m} \frac{\partial z_m}{\partial u}$$
  - *Concrete Gain:* Only `~1,200` FP16 parameters = **`2,400 B` (`5.2×` smaller than `.fntc` V1)**—letting **six entire materials reside simultaneously inside a `16 KiB` `var<workgroup>` tile** while eliminating noisy finite-difference normal taps!

- **`M-009` — Chebyshev-KAN Neural Cloth & Muscle Deformer (`MLDeformer` Replacement)** (`foreplay-core::controlrig_deformer`, `foreplay-render` · `MPL-2.0`)
  - *Math Formulation:* Map active joint twist-swing parameters $\mathbf{q} \in [-1,1]^J$ through a localized sparse Chebyshev-KAN predicting PCA modal deformation weights $\mathbf{w}(\mathbf{q}) \in \mathbb{R}^{24}$ applied to pre-computed mesh deformation basis vectors $\Delta \mathbf{V} = \sum_{m=1}^{24} w_m(\mathbf{q}) \mathbf{B}_m$.
  - *Concrete Gain:* Shrinks a `180 MB` `UE_5.9` `MLDeformer` garment/flesh asset to **`38 KB`** running natively inside WebGPU vertex/compute shaders in `< 0.04 ms` per hero character.

- **`M-010` — Rational-KAN (`Padé [3/3]` Edge Activations) for Sub-Texel Sharp Grout, Brick & Rivets** (`foreplay-render::ntc`, `foreplay-export` · `MPL-2.0` / `GPL-3.0-only`)
  - *Math Formulation:* Replace polynomial-only KAN edges with rational Jacobi/Padé univariate curves:
    $$\psi_{ij}(x) = \frac{p_0 + p_1 x + p_2 x^2 + p_3 x^3}{1 + |q_1 x + q_2 x^2 + q_3 x^3|}$$
  - *Concrete Gain:* Captures steep step transitions (mortar joints, brushed scratches, machined panel seams) without Gibbs ringing at **`8×` fewer parameters** than ReLU MLPs and without explicit SDF edge textures.

- **`M-011` — Fourier-KAN (`C^∞` Torus-Periodic Basis) for Zero-Seam Seamless Materials** (`foreplay-render`, `foreplay-export` · `MPL-2.0` / `GPL-3.0-only`)
  - *Math Formulation:* Construct every 1D edge strictly over harmonic modes on $S^1$: $\phi_{ij}(u) = c_0 + \sum_{k=1}^{4} \left(a_{ijk}\cos(2\pi k u) + b_{ijk}\sin(2\pi k u)\right)$ using multi-angle recurrence $c_k = 2c_1 c_{k-1} - c_{k-2}$ (`1` `cos`/`sin` pair evaluates all $K$ harmonics!).
  - *Concrete Gain:* Mathematically impossible to produce tile edge seams ($f(0) \equiv f(1)$, $\nabla f(0) \equiv \nabla f(1)$ identically to machine epsilon) while compressing seamless architectural PBR tiles to `< 1.8 KiB`.

- **`M-012` — KAN-Encoded Continuous HRTF & Pinna Notch Synthesis (`Zero KEMAR Tables`)** (`foreplay-audio::spatial3d` · `MPL-2.0`)
  - *Math Formulation:* Fit a `[3 -> 6 -> 8]` Chebyshev-KAN mapping continuous $(\sin\theta_{\text{az}}, \cos\theta_{\text{az}}, \sin\phi_{\text{el}})$ directly to ear-pair `[ITD, ILD, f_pinna1, Q_1, g_1, f_pinna2, Q_2, g_2]` biquad filter parameters.
  - *Concrete Gain:* Replaces `12–40 MB` HRIR/SOFA convolution wavetables with **`1.1 KiB` of coefficients** evaluated per-sound-source on state change (`0` audio-thread allocations, infinite spatial smoothness with zero head-turn zippering).

- **`M-013` — `L0`-Sparsified KAN -> Dead-Edge-Pruned Static WGSL AST Emitter** (`foreplay-export`, `foreplay-render::bobbin_jit` · `GPL-3.0-only` / `MPL-2.0`)
  - *Math Formulation:* During offline fitting, optimize with differentiable Hard-Concrete $L_0$ gates $z_{ij} \in \{0, 1\}$ on every KAN edge; prune the 80%–88% dead edges where $|c_{ijk}| < \tau$, then emit specialized inline WGSL functions per material slot.
  - *Concrete Gain:* Cuts runtime KAN evaluation cost by **`5×`** (from ~450 FMAs down to ~80 FMAs per pixel) with `< 0.002` SSIM delta.

- **`M-014` — Hybrid KAN Base + `1-Bit/2-Bit` Micro-Residual Patch (`99%` Pure Math + `1%` High-Entropy Salt)** (`foreplay-render::ntc` · `MPL-2.0`)
  - *Math Formulation:* Factorize photographic or graffiti-covered surfaces as $M(u,v) = \text{KAN}_{\text{2KB}}(u,v) + \Delta_{\text{2bpp}}(u,v)$ where the residual $\Delta$ is quantized to 2 bits per channel via Lloyd-Max centroids after subtracting the smooth KAN surface.
  - *Concrete Gain:* Delivers crisp photographic text/decals/logos atop pure mathematical surfaces at **~`0.75` bits/pixel** (`20×` smaller than BC7, `SSIM >= 0.985`).

---

### 1.3 Gabor Wavelets, Koopman Spectral Operators, Tensor-Trains & Program Synthesis (`M-015–M-028`)

- **`M-015` — WIRE (Complex Gabor Wavelet Implicit Fields) With Spatial Tile Culling** (`foreplay-render`, `foreplay-polyamour` · `MPL-2.0`)
  - *Math Formulation:* Represent 2D/3D detail fields or sculpted reliefs as a sparse linear combination of oriented complex Gabor atoms $\psi_m(\mathbf{x}) = \exp\!\left(-\| \mathbf{S}_m \mathbf{R}_m (\mathbf{x}-\boldsymbol{\mu}_m)\|^2\right) e^{i \boldsymbol{\omega}_m^T (\mathbf{x}-\boldsymbol{\mu}_m)}$. Because Gaussian tails decay exponentially, truncate support at $3\sigma$.
  - *Concrete Gain:* Unlike global MLPs (which evaluate all 6,288 weights at every pixel), each screen tile culls 95% of atoms up front and evaluates only the `4–8` overlapping Gabor wavelets (`~32` FMAs/pixel!).

- **`M-016` — Neural Koopman Eigen-Operators ($\mathbf{z}(t) = e^{\Lambda t}\mathbf{z}_0$) for $O(1)$ Nonlinear Cloth, Fluid & Muscle Simulation** (`foreplay-physics`, `foreplay-core` · `MPL-2.0`)
  - *Math Formulation:* Learn an invertible autoencoder lifting nonlinear state $\mathbf{x} \in \mathbb{R}^{3N}$ to Koopman coordinates $\mathbf{z} = \mathcal{E}(\mathbf{x}) \in \mathbb{C}^r$ (`r = 16..32`) where dynamics evolve strictly linearly via block-diagonal complex eigenvalues $\lambda_k = -\sigma_k + i\omega_k$:
    $$\mathbf{z}(t + \Delta t) = \text{diag}(e^{(-\sigma_k + i\omega_k)\Delta t})\,\mathbf{z}(t), \qquad \hat{\mathbf{x}}(t) = \mathcal{D}(\mathbf{z}(t))$$
  - *Concrete Gain:* Advances complex fluttering capes, splashing banners, or breathing chests **across ANY time jump $\Delta t$ in $O(r)$ complex multiplies (`< 150` FLOPs)**—allowing instant deterministic time-scrubbing in `foreplay-atlas` and zero substeps!

- **`M-017` — Koopman Spectral LQR for Real-Time Active Ragdoll Balance & Parkour Recovery** (`foreplay-physics::euphoria_ragdoll`, `foreplay-ai` · `MPL-2.0`)
  - *Math Formulation:* Fit a controlled bilinear/linear Koopman system $\mathbf{z}_{t+1} = \mathbf{A}\mathbf{z}_t + \mathbf{B}\mathbf{u}_t$ over humanoid balance states; solve the Discrete Algebraic Riccati Equation (`DARE`) offline once to obtain closed-form feedback gain $\mathbf{K}$, yielding optimal joint torques $\mathbf{u}_t = -\mathbf{K}\mathcal{E}(\mathbf{x}_t)$ at runtime.
  - *Concrete Gain:* Replaces slow iterative nonlinear MPC (`5–15 ms` per character) with a single matrix-vector product (**`< 2 µs` per active ragdoll**, enabling 1,000 stumbling/balancing NPCs simultaneously!).

- **`M-018` — Tensor-Train (`TT`) & Quantized Tensor-Train (`QTT`) Factorization of 6D BTFs & 4D Lightfields (`100,000×` Compression)** (`foreplay-render`, `foreplay-export` · `MPL-2.0` / `GPL-3.0-only`)
  - *Math Formulation:* Express a 6D Bidirectional Texture Function $T(u, v, \theta_i, \phi_i, \theta_o, \phi_o)$ as a chain of 6 tiny rank-$r_k$ (`r <= 8`) factor cores via TT-SVD:
    $$T(i_1,\dots,i_6) \approx \sum_{\alpha_1=1}^{r_1}\dots\sum_{\alpha_5=1}^{r_5} G_1[i_1,\alpha_1]\, G_2[\alpha_1,i_2,\alpha_2]\cdots G_6[\alpha_5,i_6]$$
    Store indices quantized in FP16/INT8 inside `var<workgroup>`.
  - *Concrete Gain:* Compresses a **`12 GB` measured velvet/carpet/brush-metal 6D BTF down to `< 120 KB`** (**`100,000×` reduction**), decoded in `4` small register matrix-vector chains with authentic view- and light-dependent micro-parallax!

- **`M-019` — Canonical Polyadic (`CP`) & Tucker Low-Rank Decomposition of 4D Volumetric Smoke & Pyro** (`foreplay-render`, `foreplay-physics::chaos_flesh_vehicles_fluids` · `MPL-2.0`)
  - *Math Formulation:* Approximate a 4D density/emission grid $V(x,y,z,t)$ as $R=24$ separable 1D outer-product curves:
    $$V(x,y,z,t) \approx \sum_{r=1}^{24} \sigma_r\, a_r(x)\, b_r(y)\, c_r(z)\, d_r(t)$$
    Represent each 1D profile $a_r, b_r, c_r, d_r$ as a 16-knot cubic spline (`64 B` each).
  - *Concrete Gain:* Turns an `800 MB` OpenVDB explosion animation into **`6.1 KB` of 1D splines** (`> 100,000×` smaller) that ray-march at arbitrary resolution with analytical transmittance!

- **`M-020` — AI-Synthesized Inverse-Procedural Operator DAGs (`.kkrieger` Meets RL/MCTS Program Synthesis)** (`foreplay-polyamour::polyops`, `foreplay-export` · `GPL-3.0-only`)
  - *Math Formulation:* Formulate 3D prop/architecture modeling as finding the shortest typed operator sequence $P = (o_1, \dots, o_m)$ in `PolyOps` (`Box/Cylinder -> LoopCut -> Extrude -> Bevel -> Boolean -> NoiseDisplace -> Mirror`) minimizing Chamfer + normal-map perceptual loss plus MDL code length $L(P)$. Optimize discrete ops via MCTS and continuous float knobs via differentiable mesh/SDF gradient descent.
  - *Concrete Gain:* Converts scanned 50 MB rocks, pillars, crates, and gothic arches into **`128–512 B` parametric recipes** yielding infinite non-repeating procedural variants on-device (`#319` player workbench compatible!).

- **`M-021` — Differentiable Substance-Style Shader Graph Inversion (Automated PBR-to-DAG Distiller)** (`foreplay-export::impossible_port_transcoder`, `foreplay-render` · `GPL-3.0-only` / `MPL-2.0`)
  - *Math Formulation:* Construct a differentiable 16-op texture synthesis DAG (Voronoi distance, FBM octave weights, slope-blur kernel, directional warp, curvature blend, color ramp) in WGSL/PyTorch; fit parameters via AdamW + multi-scale Gram-matrix + SSIM loss against arbitrary Megascans tiles.
  - *Concrete Gain:* Automatically turns imported 4K texture sets into resolution-independent `< 300 B` procedural recipes during `Impossible Ports` transcoding (`0` VRAM texture bloat).

- **`M-022` — Neural Radiance-Transfer Surrogates (Geometry Curvature -> Multi-Bounce GI SH Lobes)** (`foreplay-render::lumen_zero` · `MPL-2.0`)
  - *Math Formulation:* Train a compact `[8 -> 16 -> 12]` network mapping local vertex/cluster features `[normal, mean_curvature, sky_cone_angle, ground_albedo, local_thickness]` directly to L1 RGB spherical harmonic indirect bounce offsets $\Delta L_{\text{bounce}}$.
  - *Concrete Gain:* Synthesizes plausible multi-bounce cavity darkening and color bleeding on deformable characters/foliage in **`< 60` ALU ops** with **0 rays traced**.

- **`M-023` — Latent Manifold Species Generators (`16-Float` Botanical & Geological DNA)** (`foreplay-polyamour`, `foreplay-core::pcg` · `MPL-2.0`)
  - *Math Formulation:* Train an offline Variational Autoencoder (`VAE`) over `L-system` / `SpaceColonization` tree/rock structural descriptors, retaining only the smooth 16-float latent decoder `G_dna(z)` as a 2-layer tiny polynomial matrix.
  - *Concrete Gain:* Sampling any world-seed hash $z \in [-2,2]^{16}$ generates guaranteed structurally sound, silhouette-distinct trees/boulders/corals (`0` broken self-intersections, `< 2 KB` generator code).

- **`M-024` — Hamiltonian Neural Networks (`HNN`) for Energy-Conserving Nonlinear Surrogate Physics** (`foreplay-physics` · `MPL-2.0`)
  - *Math Formulation:* Rather than predicting unconstrained forces (which diverge over long runs), fit a tiny polynomial/KAN scalar energy $\mathcal{H}_\theta(\mathbf{q}, \mathbf{p})$ and integrate canonical symplectic flow:
    $$\dot{\mathbf{q}} = \frac{\partial \mathcal{H}_\theta}{\partial \mathbf{p}}, \qquad \dot{\mathbf{p}} = -\frac{\partial \mathcal{H}_\theta}{\partial \mathbf{q}}$$
  - *Concrete Gain:* Complex orbital mechanics, nonlinear vehicle shocks, and soft-tissue oscillators remain **provably energy-bounded forever**, eliminating catastrophic physics explosions in 24-hour dedicated server runs.

- **`M-025` — Lagrangian Neural Surrogates (`LNN`) in Generalized Joint Coordinates** (`foreplay-physics` · `MPL-2.0`)
  - *Math Formulation:* Learn positive-definite mass-inertia metric $\mathbf{M}_\theta(\mathbf{q}) = \mathbf{L}_\theta \mathbf{L}_\theta^T + \epsilon \mathbf{I}$ and potential $V_\theta(\mathbf{q})$, computing Euler-Lagrange accelerations directly in minimal coordinates (zero constraint stabilization springs required!).
  - *Concrete Gain:* Simulates complex 6-link crane/suspension/mecha chains at **50× higher stability per step** with zero joint separation drift.

- **`M-026` — Spectral Fourier Neural Operator (`FNO`) Preconditioner for Real-Time Fluid Pressure Poisson Solvers** (`foreplay-physics::chaos_flesh_vehicles_fluids`, `foreplay-render::water` · `MPL-2.0`)
  - *Math Formulation:* Solve $\nabla^2 p = \nabla \cdot \mathbf{u}^*$ by executing 1 workgroup 2D/3D FFT, multiplying spectral bins by learned/analytical multi-scale Green's multiplier $W(\mathbf{k}) = \frac{-1}{\|\mathbf{k}\|^2} + \hat{R}_\theta(\mathbf{k})$ (`4×4` low-frequency mixing weights!), inverse FFT, plus 2 Red-Black SOR polish passes.
  - *Concrete Gain:* Achieves 40-iteration Poisson pressure convergence in **1 spectral pass + 2 local passes (`15×` speedup)** for live puddles, boat wakes, and pyro clouds.

- **`M-027` — Inverse Modal + Transient Audio Distiller (`20 GB .wav` -> `200 B Klank` Formulas)** (`foreplay-audio::physical_metasound`, `foreplay-export` · `MPL-2.0` / `GPL-3.0-only`)
  - *Math Formulation:* Decompose recorded audio $s(t)$ via Sparse Matching Pursuit over complex exponentially damped sinusoids $s(t) \approx \sum_{k=1}^{16} A_k e^{-\gamma_k t} \cos(2\pi f_k t + \phi_k) + e_{\text{noise}}(t) * h_{\text{env}}(t)$, solved via ESPRIT / Prony's eigenvalue method + differentiable residual polish.
  - *Concrete Gain:* Converts an entire `20 GB` sword/footstep/gunshot/glass-break `.wav` library into **`< 200 B` per sound** fed straight into `Klank`'s zero-alloc ZDF modal resonator banks—and dynamically pitch/damping-scalable by impact velocity and material wetness!

- **`M-028` — Futamura Partial-Evaluation Monolithic Shader Specializer (`IR + Material + Lights -> Zero-Branch Kernel`)** (`foreplay-render::bobbin_jit`, `foreplay-export` · `MPL-2.0` / `GPL-3.0-only`)
  - *Math Formulation:* Apply first-order Futamura projection over `foreplay-ir` + symbolic material formulas + static directional/area `SG` light sets at scene cook time: fold constant dot-products, strip unused BSDF terms, fuse material decode + lighting + tone-map into one single-pass SPIR-V/WGSL register loop.
  - *Concrete Gain:* Eliminates `80%` of G-Buffer/VisBuffer intermediate memory traffic and shader instruction divergence on locked hardware targets (Steam Deck, WebGPU, SexOS handheld).

---

## Part II (`M-029–M-058`): N64 (`4 KB` TMEM), PS1/PS2 (`VU1` `16 KB` Scratchpad), Saturn, Dreamcast & Demoscene Black-Magic Re-Invented for Modern Silicon

### The Hardware Isomorphism: Classic Console Scratchpads == Modern GPU Workgroup SRAM

Classic console wizards did not magically defy physics—they **exploited on-chip fast SRAM locality**. When Factor 5 (*Star Wars: Rogue Squadron*), Rare (*Banjo-Kazooie*, *Conker's Bad Fur Day*), and Nintendo EAD (*Super Mario 64*, *Wave Race 64*, *Ocarina of Time*) built lush 3D worlds out of **`4,096 bytes` of N64 TMEM**, they created a programming discipline that maps **1-to-1** onto modern WebGPU/Metal/Vulkan compute & mesh shaders:

| Classic Console Silicon | Historical On-Chip Budget | Modern Silicon Equivalent | Modern On-Chip Budget | Modern Foreplay Upgrade Opportunity |
| :--- | :---: | :--- | :---: | :--- |
| **N64 RDP `TMEM`** | **`4,096 B` (`4 KiB`)** | WGSL `var<workgroup>` / Apple Tile Memory | `16–64 KiB` (`16,384–65,536 B`) | Stage tiny coprime micro-tiles + palettes + LUTs **once** per tile; run 100× combiner algebra with **`0` external VRAM fetches**! |
| **N64 RSP (`IMEM` + `DMEM`)** | `4 KiB` + `4 KiB` | Mesh Shader / WGSL Compute Workgroup | `32 KiB` SRAM + `256` regs/lane | Decompress differential heightfields, skin bones, and generate triangles **strictly inside SRAM** before rasterization. |
| **PS2 `VU1` (`16 KB` Micro + Data)** | `16 KiB` double-buffered | Compute Vertex Amplification -> `VisBuffer` | `32 KiB` workgroup | Stream **`32 B` parametric seeds** (Bézier patches, cables, grass blades) and emit micro-triangles without VRAM vertex buffers! |
| **Dreamcast `PowerVR2` (TBDR)** | Tile depth/stencil regs | Apple TBDR / `VisBuffer` Tile Compute | On-chip tile registers | Evaluate shadow/fog/decal **modifier volumes** completely in tile registers **before writing 1 pixel to RAM**. |
| **GameCube/Wii `TEV` (16-Stage)** | `4` RGBA regs × `16` stages | Branchless FMA Register Pipeline | `vec4<f32>` hardware FMAs | Compile arbitrary material shading into `16` zero-branch `lerp(d, c, b) + a` ops with deterministic clock cycle count. |
| **Sega Saturn `VDP1` / `VDP2`** | Quad warp + Mode-7 planes | Analytic Ray-Quad / Ray-Plane Fragment | `0` extra vertex buffers | Render infinite deserts/oceans/clouds & volumetric boxes as **single 2-triangle quads** solved analytically per pixel. |
| **PS1 `GTE` + `2 KB` Scratchpad** | `2 KiB` zero-wait D-Cache | CPU L1 Cache-Pinned SoA Micro-Arena | `32–64 KiB` L1D | Pin active physics island / audio mixer strictly in L1 (`0` DRAM stalls); replace slow math with bit-aliased IEEE-754 integer ops. |

---

### 2.1 N64 (`4 KB` TMEM) & GameCube `TEV` Combiner Alchemy (`M-029–M-034`, `M-039`, `M-048–M-051`)

- **`M-029` — N64 Two-Cycle Combiner Interference `(A - B) * C + D` Over Irrational UV Ratios (`0` VRAM Repeat-Free Worlds)** (`foreplay-render::console_magic` · `MPL-2.0`)
  - *Math Formulation:* Load **two** tiny `32×32` `u8` basis fields $T_1, T_2$ (`2,048 B` total—half of N64 TMEM!) into `var<workgroup>`. Evaluate them at coprime/irrational scale and golden-angle rotated coordinates:
    $$\mathbf{u}_1 = s_0 \mathbf{p}, \qquad \mathbf{u}_2 = \varphi \, \mathbf{R}(\theta_{\text{irr}}) \mathbf{p}, \quad \varphi = \frac{1+\sqrt{5}}{2}, \; \theta_{\text{irr}} = \arccos(3/5) \approx 53.13^\circ$$
    Chain two N64 RDP-style combiner stages (`(A - B) * C + D`):
    $$X = (T_1(\mathbf{u}_1) - T_2(\mathbf{u}_2)) \cdot k_{\text{mod}} + T_1(\mathbf{u}_1 \cdot \sqrt{2}), \qquad Y = (X - c_0) \cdot T_2(\mathbf{u}_2 \cdot \pi/2) + \text{bias}$$
  - *Concrete Gain:* Because $\gcd(1, \varphi, \sqrt{2})$ is irrational, the beat pattern never repeats across **`> 1,000,000` meters** of cliff face, forest floor, or asphalt using **only `2 KiB` of shared SRAM and `0` main-VRAM texture fetches**.

- **`M-030` — N64 `CI4`/`CI8` Multi-Palette Shared Micro-Atlas in `var<workgroup>` (`PaletteIndexedMaterialTable` V2)** (`foreplay-render::console_magic` · `MPL-2.0`)
  - *Math Formulation:* Pack `64×64` texel micro-detail patterns as **4-bit indices (`2,048 B`)** (8 texels per `u32` word via `(word >> (idx * 4u)) & 0xFu`) paired with a `256`-entry `16-entry × 16-biome` color+roughness+metalness palette (`1,024 B`).
  - *Concrete Gain:* **Up to 16 distinct biomes or wear states** (dry moss, wet slate, scorched steel, frost-covered bark) render from the exact same `2 KiB` structural index map simply by swapping a `64 B` palette offset (`0` duplicate textures!).

- **`M-031` — Nintendo EAD / Rareware Vertex-Color Radiosity & Bent-Normal AO (`Zero Lightmap VRAM`)** (`foreplay-render`, `foreplay-polyamour` · `MPL-2.0`)
  - *Math Formulation:* Bake offline diffuse sky occlusion + multi-bounce directional ground bounce directly into per-vertex `RGB9E5` irradiance + `4-bit` local tangent bent-normal tilt inside `QuantizedMeshletVertex` (`vram_lean.rs`), interpolated barycentrically across `VeloCluster` micro-meshlets (where triangles are only `1–4` pixels wide!).
  - *Concrete Gain:* Because `VeloCluster` / Nanite triangles already approach texel density, per-vertex baked irradiance gives **`100 MB` lightmap quality at `0` lightmap texture memory and `0` UV unwrap distortions** (`Conker` / `Banjo-Kazooie` perfected!).

- **`M-032` — N64 3-Tap Triangular (2.5D Barycentric) Texture Filtering (`25%` Fewer Fetches + Smooth Hex Silhouettes)** (`foreplay-render` · `MPL-2.0`)
  - *Math Formulation:* Given fractional texel coordinates $(f_x, f_y) \in [0,1]^2$, replace standard 4-tap bilinear filtering with N64's exact 3-tap triangle interpolation split along $f_x + f_y \lessgtr 1$:
    $$w_0 = 1 - f_x - f_y, \; w_1 = f_x, \; w_2 = f_y \quad (\text{if } f_x + f_y \le 1)$$
    else reflect $(f_x, f_y) \leftarrow (1 - f_y, 1 - f_x)$ and sample opposite corner $(1,1)$.
  - *Concrete Gain:* Cuts software/compute `var<workgroup>` texel reads by **`25%`** (`3` taps vs `4`) while eliminating bilinear diamond grid artifacts on steep UV warps!

- **`M-033` — Factor 5 N64 Microcode Terrain Decompression Inside `var<workgroup>` (`Rogue Squadron` Streaming)** (`foreplay-render`, `foreplay-core::tilemap_terrain` · `MPL-2.0`)
  - *Math Formulation:* Store terrain tiles as `4-bit` / `6-bit` zig-zag second-order spatial deltas:
    $$\Delta^2 h_{i,j} = h_{i,j} - \left(h_{i-1,j} + h_{i,j-1} - h_{i-1,j-1}\right)$$
    Reconstruct heights via parallel workgroup prefix scan (`subgroupInclusiveAdd`) directly in SRAM, computing finite-difference normals on the fly without storing normal maps or vertex buffers!
  - *Concrete Gain:* A **`16 km × 16 km` terrain at `0.5 m` posting** (`1 billion` grid points) compresses from `4 GB` down to **`< 64 MB`** (`0.5 bits/meter` quantized delta stream), expanding in `< 0.1 ms` per visible patch inside `var<workgroup>`.

- **`M-034` — Factor 5 Dual-Phase Analytic Fresnel & Spherical Environment Reflection (`Wave Race 64` Water in `< 512 B`)** (`foreplay-render::water`, `foreplay-render::console_magic` · `MPL-2.0`)
  - *Math Formulation:* Combine two counter-drifting `16×16` derivative slope kernels $(\nabla h_1, \nabla h_2)$ in SRAM with an analytic 16-entry polynomial sky-horizon + sun-glint curve evaluated over $\mathbf{R} = \text{reflect}(-\mathbf{V}, \mathbf{N})$:
    $$L_{\text{water}} = F_{\text{schlick}}(\mathbf{N}\cdot\mathbf{V}) \cdot \text{SkyPoly}(R_y) + (1 - F) \cdot \mathbf{c}_{\text{deep}} e^{-\sigma_a d} + \text{SG}_{\text{sun}}(\mathbf{R})$$
  - *Concrete Gain:* Renders sparkling, physically plausible ocean/river/puddle reflections in **`< 512 B` of SRAM and `0` SSR passes** on Steam Deck / WebGPU / mobile tiers.

---

### 2.2 PS1 / PS2 / Saturn / Dreamcast Tile & Scratchpad Black-Magic (`M-035–M-042`, `M-050–M-053`, `M-056–M-058`)

- **`M-035` — PS1 / Saturn `2 KB` Scratchpad-Pinned Physics & ECS Micro-Islands (`Zero L2/DRAM Cache Misses`)** (`foreplay-physics`, `foreplay-core` · `MPL-2.0`)
  - *Math Formulation:* Partition active physics constraint islands into L1-resident slices `<= 16 KiB` (`128` bodies × `64 B` + `256` constraints × `32 B`); run `10` Gauss-Seidel / XPBD iterations entirely inside L1 cache before writing dirty transforms back out once.
  - *Concrete Gain:* Eliminates **`90%` of pointer-chasing L3/DRAM stalls** during dense ragdoll/debris pileups (**`3×–6×` higher CPU throughput**).

- **`M-036` — PS2 `VU1` Parametric Geometry Amplification (Bézier, Pipes, Foliage From `32-Byte` Seeds)** (`foreplay-render`, `foreplay-polyamour` · `MPL-2.0`)
  - *Math Formulation:* Upload only `32-byte` cubic Bézier / Catmull-Rom patch descriptors `(P0, P1, P2, P3, r0, r1, mat_id)` to VRAM; each GPU workgroup evaluates Bernstein basis $B_i^3(t)$ via de Casteljau's linear interpolations directly into `var<workgroup>` and emits micro-triangles straight to the `VisBuffer` compute rasterizer.
  - *Concrete Gain:* Renders **millions of lush swaying grass blades, cables, pipes, tree branches, and arched aqueducts with `0` static vertex buffers in VRAM (`> 50×` geometry compression)**!

- **`M-037` — PS2 `GS` Stochastic Sub-Pixel Alpha-Dither + Temporal Reconstruction (`Zero-Sort` Hair & Foliage)** (`foreplay-render::lumen_vsm_hair_volumes` · `MPL-2.0`)
  - *Math Formulation:* Replace heavy sorted alpha blending / `AVBOIT` on mobile/WebGPU tiers with spatio-temporal `R2` blue-noise alpha hashing:
    $$\text{discard if } \alpha < \text{frac}\left(h_{\text{BN}}(x,y) + \varphi \cdot (t \bmod 8)\right)$$
    resolved cleanly across frames by temporal accumulation (`ForeplaySR` / TAAU).
  - *Concrete Gain:* Renders dense overlapping canopies, grass, chainmail, and fur with **`0` back-to-front sorting, `1×` depth overdraw, and full hardware early-Z culling**.

- **`M-038` — Dreamcast PowerVR2 Tile-Space Analytic Modifier Volumes (`Zero-VRAM` Shadows, Fog & Decals)** (`foreplay-render::visbuf_pipeline`, `foreplay-render::megalights_substrate` · `MPL-2.0`)
  - *Math Formulation:* Bin convex shadow frusta, volumetric fog ellipsoids, and OBB decals to `16×16` screen tiles via workgroup plane-intersection; inside the unified shade pass, test each pixel's reconstructed world position $\mathbf{p}$ against the tile's `<= 8` local convex half-spaces ($\mathbf{n}_k \cdot \mathbf{p} + d_k \le 0$) strictly inside registers!
  - *Concrete Gain:* Resolves crisp dynamic shadow volumes, volumetric spotlights, and projecting bullet/scorch decals **without writing shadow-stencil buffers or decal G-buffers to DRAM** (`0` extra bandwidth!).

- **`M-039` — GameCube `TEV` 16-Stage Branchless Combiner Register Pipeline** (`foreplay-render` · `MPL-2.0`)
  - *Math Formulation:* Compile artist surface graphs into a fixed array of `N <= 16` packed instructions `(op, a_sel, b_sel, c_sel, d_sel, clamp)` executing over 4 `vec4<f32>` registers:
    $$R_{\text{dst}} = \text{clamp}\!\left(D + \text{mix}(A, B, C)\right)$$
  - *Concrete Gain:* Zero shader divergence, zero register spilling, and **1 shader PSO executes 10,000 visually distinct stylized/PBR materials** (`#164` `n64recomp` + `#178` `bobbin_jit` unified!).

- **`M-040` — Sega Saturn `VDP2` Single-Quad Infinite Analytic Horizon Planes (Desert, Ocean, Cloud Decks)** (`foreplay-render::celestial`, `foreplay-render::water` · `MPL-2.0`)
  - *Math Formulation:* Draw **1 full-screen triangle/quad** for infinite oceans, cloud strata, and desert floors; compute exact ray-plane hit $t = \frac{y_{\text{plane}} - o_y}{d_y}$ per pixel plus exact analytic screen-space derivatives $(\partial u/\partial x, \partial v/\partial y)$ from camera Jacobian for alias-free horizon filtering.
  - *Concrete Gain:* **`0` terrain geometry draws** for infinite flat/undulating horizons (`Mode-7` / `VDP2 RBG0` reborn in 64-bit precision!).

- **`M-041` — Sega Saturn `VDP1` Analytic Ray-Box / Ray-Ellipsoid Impostors (`6` Verts = True 3D Parallax)** (`foreplay-render::console_magic` · `MPL-2.0`)
  - *Math Formulation:* Upgrade `OctahedralImpostorAtlas` for hard-surface props (crates, pillars, skyscrapers, vehicles): render a bounding billboard/box proxy and execute Kay-Kajiya slab intersection (`t_min = max(t0), t_max = min(t1)` in **9 FMAs**) against micro-voxel/box silhouettes, writing **true per-pixel depth** into `VisBuffer`!
  - *Concrete Gain:* Distant city blocks, machinery, and stacked cargo have **100% crisp perspective parallax and exact self-shadowing** at just `12` triangles per building!

- **`M-042` — Luma-Chroma (`OKLab` / `YCoCg`) Spherical MatCap Factorization (`1 KiB` Studio Lighting)** (`foreplay-render::console_magic` · `MPL-2.0`)
  - *Math Formulation:* Project view-space normal $\mathbf{n}_v = (\mathbf{V}\mathbf{n})$ onto a dual-resolution hemispherical MatCap packed inside `var<workgroup>`: `32×32` `u8` high-frequency Luma $Y(\mathbf{n}_v)$ (`1,024 B`) + `8×8` `u8x2` Chroma `(Co, Cg)` (`128 B`), modulated by live dynamic sun/rim tints.
  - *Concrete Gain:* Captures rich multi-light studio rim-lighting, wet clearcoat sheen, and artistic ink/clay shading inside **`1.15 KiB` of SRAM** with `1` shared-memory lookup (`0` shadow maps or IBL cubemaps needed on micro-profile!).

---

### 2.3 Bit-Level Transcendentals, Projective Geometric Algebra (`PGA`), Space-Filling Curves & Demoscene Algebra (`M-043–M-058`)

- **`M-043` — Quake / N64 IEEE-754 Bit-Cast Transcendentals (`fast_log2`, `fast_exp2`, `fast_pow`, `fast_rsqrt`)** (`foreplay-render`, `foreplay-audio` · `MPL-2.0`)
  - *Math Formulation:* Exploit IEEE-754 `f32` representation $x = 2^{e}(1 + m)$ (`bitcast<i32>(x)`):
    $$\text{fast\_log2}(x): \quad \text{let } i = \text{bitcast}\langle i32 \rangle(x);\; e = \text{f32}((i \gg 23) - 127);\; m = \text{bitcast}\langle f32 \rangle((i \mathbin{\&} \text{0x7FFFFF}) \mathbin{|} \text{0x3F800000});$$
    $$\log_2(x) \approx e + (-0.344848\,m^2 + 2.024666\,m - 1.674873)$$
    Invert cleanly via `(int_pow2 + cubic_mantissa)` for `exp2`, computing $x^\gamma = \text{exp2}(\gamma \cdot \text{log2}(x))$ in **`7` ALU ops** (error `< 2e-4`).
  - *Concrete Gain:* Speeds up Schlick Fresnel, Beer-Lambert volumetric absorption, ACES gamma curves, and audio dB/octave scaling by **`4×–6×`** by bypassing saturated GPU SFU units!

- **`M-044` — Minimax Remez & Padé Rational Approximations (`atan2`, `acos`, `sin/cos`, `erf` in `3–5` FMAs)** (`foreplay-render`, `foreplay-physics`, `foreplay-audio` · `MPL-2.0`)
  - *Math Formulation:* Replace expensive inverse trig (`acos` in spherical harmonics/IK, `atan2` in octahedral/azimuth math) with odd-degree minimax Remez polynomials, e.g. `acos(x)` on $x \in [0, 1]$:
    $$\arccos(x) \approx \sqrt{1 - x} \cdot \left(1.5707288 - 0.2121144 x + 0.0742610 x^2 - 0.0187293 x^3\right)$$
    and Padé rational approximation for $\tanh(x) \approx \frac{x(27 + x^2)}{27 + 9x^2}$ (audio soft-clipper & neural activation!).
  - *Concrete Gain:* Pure FMA execution at **4× peak GPU/SIMD throughput** with zero NaN divergence on domain boundaries (`|x| = 1.0 + 1e-7`).

- **`M-045` — Projective Geometric Algebra (`PGA` $\mathbb{R}_{3,0,1}$) 8-Float Motors Replacing `64 B` `Mat4`s** (`foreplay-core`, `foreplay-physics`, `foreplay-render` · `MPL-2.0`)
  - *Math Formulation:* Represent every rigid body pose, bone transform, camera, and screw velocity as an 8-float dual-quaternion Motor $M = \mathbf{q}_r + \epsilon\,\mathbf{q}_d \in \mathcal{G}^+_{3,0,1}$ (`32 B` instead of `64 B` `Mat4`). Compose transforms via Clifford product $M_{AB} = M_A M_B$ (`48` FLOPs vs `64` for `Mat4`), transform points/planes/lines uniformly via sandwich $X' = M X \widetilde{M}$, and blend skinning/keyframes via exact **DLB / ScLERP** $\frac{(1-t)M_0 + t M_1}{\|(1-t)M_0 + t M_1\|}$ (`1` `rsqrt`, **no singular matrix shearing!**).
  - *Concrete Gain:* Cuts transform buffer bandwidth, skeleton cache footprint, and ECS `TransformSoa` size **in half (`50%` smaller)** while unifying rigid-body kinematics, IK screws, and frustum plane transforms!

- **`M-046` — 3D Morton (`Z-Order`) & Hilbert Curve Cache-Oblivious Spatial Storage** (`foreplay-core`, `foreplay-render`, `foreplay-physics` · `MPL-2.0`)
  - *Math Formulation:* Map 3D integer brick/splat/entity coordinates $(x,y,z)$ onto 1D memory index via bit-interleaving ("magic bits" shift-mask in 12 integer ops, or BMI2 `pdep`):
    $$m(x,y,z) = \text{part1by2}(x) \mathbin{|} (\text{part1by2}(y) \ll 1) \mathbin{|} (\text{part1by2}(z) \ll 2)$$
    Use 3D Hilbert Gray-code rotations for zero-jump traversal across brick boundaries.
  - *Concrete Gain:* Cuts L2/TLB cache misses by **`4×–8×`** during 3D ray-marching (`sdf_caves.rs`), 3DGS tile sorting, and `MassEntity` spatial neighbor queries!

- **`M-047` — `.kkrieger` Stack-Machine Constructive Mesh Bytecode (`< 128 B` Architectural & Hard-Surface Props)** (`foreplay-polyamour::polyops`, `foreplay-export` · `MPL-2.0` / `GPL-3.0-only`)
  - *Math Formulation:* Encode procedural `HalfEdgeMesh` assets as a compact stack bytecode (`PushCube`, `SubdivideLoop`, `ExtrudeFace(d, s)`, `BevelEdge(w, segs)`, `BendAxis(θ)`, `RadialArray(N)`, `CsgUnion`) where each opcode + quantized 8-bit parameters takes **`2–4 B`**.
  - *Concrete Gain:* An entire cathedral pillar, sci-fi rifle, or stylized vehicle compiles from **`< 128 B` of bytecode** into full `VeloCluster` LOD meshlets inside a single boot/compute pass (`64 KiB` WebGPU micro-builds `#197`!).

- **`M-048` — GBA/DS `120 Hz` Animated Palette Cycling (`0`-Draw-Call Waterfalls, Neon, Lava & Caustics)** (`foreplay-render::console_magic` · `MPL-2.0`)
  - *Math Formulation:* Index emissive/fluid regions into reserved palette slots `[224..255]` (`32` entries = `1,024 B`); each frame shift palette phase $i' = (i + \lfloor t \cdot v \rfloor) \bmod 16$ inside the `var<workgroup>` uniform palette table.
  - *Concrete Gain:* Animates city-wide neon signage, rushing lava veins, magical runes, and electric arcs with **`0` dynamic vertex uploads, `0` texture writes, and `0` ALU noise evaluations**.

- **`M-049` — Pre-Baked Normal-Sphere & Curvature-AO Impostor Cards (`OctahedralImpostorAtlas` V2)** (`foreplay-render::console_magic`, `foreplay-polyamour::qem_impostor_baker` · `MPL-2.0`)
  - *Math Formulation:* Store per-texel `[oct_normal (2B), curvature_cavity (1B), mat_palette_id (1B)]` inside `OctahedralImpostorAtlas` instead of pre-baked RGB albedo alone, enabling real-time Lambert/GGX relighting from moving flashlights, explosions, and day-night sun transitions.
  - *Concrete Gain:* Distant forests and buildings (`> 120 m`) react authentically to dynamic headlights and flares while staying **2 triangles per tree (`5,000×` triangle reduction)**.

- **`M-050` — N64 `RSP` `12-Byte` Swing-Twist Bone Compression (Replacing `64 B` Skinning Matrices)** (`foreplay-assets::acl_mutable`, `foreplay-render` · `MPL-2.0`)
  - *Math Formulation:* Factor bone local rotation into octahedral swing direction (`u16x2` -> `4 B`) + axial twist (`i16` -> `2 B`) + local root-relative translation (`i16x3` -> `6 B`) = **`12 B/bone`** (vs `64 B` `Mat4` = **`5.33×` smaller**). Reconstruct bone Motor inside compute/vertex workgroup SRAM.
  - *Concrete Gain:* A 60-bone character's entire pose fits in **`720 B`**, letting **40 animated characters' skeletons reside inside one `32 KiB` workgroup SRAM block**!

- **`M-051` — GameCube `GX` Indirect Jacobian Texture Warping (`UV' = UV + J_2x2 * dW`)** (`foreplay-render` · `MPL-2.0`)
  - *Math Formulation:* Fetch a tiny `16×16` flow-derivative vector $\mathbf{d} = (d_u, d_v)$ from shared SRAM and apply an arbitrary $2\times 2$ anisotropic shear/rotation Jacobian $\mathbf{J}$ to warp underlying analytical material coordinates $\mathbf{u}' = \mathbf{u} + \mathbf{J}\mathbf{d}$ (heat shimmer, underwater caustics, cloth wind ripples, portal lensing).
  - *Concrete Gain:* Adds hypnotic fluid distortion to any procedural/KAN surface in **`4` FMAs** with `0` extra vertex subdivisions.

- **`M-052` — PS1 `Ordering Table (OT)` $O(1)$ Bucket Sort (`0` $O(N\log N)$ Sort For Particles & Decals)** (`foreplay-render` · `MPL-2.0`)
  - *Math Formulation:* Quantize view-space inverse depth $1/z$ into `1,024` buckets `head[b]` (`4 KiB` in `var<workgroup>`); insert each particle/splat/decal atomically in $O(1)$ (`next[idx] = atomicExchange(&head[b], idx)`) and walk buckets back-to-front.
  - *Concrete Gain:* Sorts `50,000` translucent smoke puffs, sparks, or far splats in **`< 0.05 ms` deterministic $O(N)$ time**, eliminating bitonic/radix sort passes on mid-tier hardware.

- **`M-053` — Amiga / C64 Copper-List Per-Scanline / Per-Tile State Scheduling** (`foreplay-render::visbuf_pipeline` · `MPL-2.0`)
  - *Math Formulation:* Maintain a compact sorted `TileCopperList` (`(tile_y, reg_id, value)` = `8 B/entry`) modifying atmosphere fog color, water caustic tint, exposure, or VRS rate smoothly across screen tile rows without breaking single-pass execution.
  - *Concrete Gain:* Eliminates redundant full-screen render-pass transitions when crossing waterlines (`submariner`/`suprasurfer` split air-water rendering in **1 single pass**!).

- **`M-054` — Over-Relaxed Sphere Tracing ($\omega = 1.6$) + Cone-Tracing Soft Shadows (`sdf_caves` 2.5× Boost)** (`foreplay-render`, `foreplay-core::sdf_caves` · `MPL-2.0`)
  - *Math Formulation:* Advance SDF rays aggressively via $t_{k+1} = t_k + \omega \, d(\mathbf{p}_k)$ ($\omega \in [1.4, 1.7]$); step back only if $r_k + r_{k+1} < \omega d_k$ (over-step certificate violation). Simultaneously track closest cone ratio for penumbra shadows:
    $$S_{\text{penumbra}} = \min_k \text{clamp}\!\left(\frac{1}{2} + \frac{k_{\text{soft}} \, d(\mathbf{p}_k)}{t_k}, \, 0, \, 1\right)$$
  - *Concrete Gain:* Cuts SDF ray-marching step count by **`2.5×–3.2×`** while yielding free smooth penumbra shadows and ambient occlusion from the primary visibility march!

- **`M-055` — Hermite Sharp-Edge Dual Contouring (`8 B/Voxel` Crisp Hard-Surface Bevels)** (`foreplay-polyamour`, `foreplay-core::sdf_caves` · `MPL-2.0`)
  - *Math Formulation:* Store per active surface cell only `[edge_mask: u16, mat: u8, edge_flag: u8, n0_oct: i8x2, n1_oct: i8x2]` (`8 B`); compute vertex inside cell via QEF quadratic error minimization $\min_{\mathbf{x}} \sum_i (\mathbf{n}_i \cdot (\mathbf{x} - \mathbf{p}_i))^2$ solved via fast `3×3` Givens SVD.
  - *Concrete Gain:* Destructible bunkers, sci-fi corridors, and carved rock retain **razor-sharp 90° edges and chamfers** with zero smoothed-blob voxel look at 8 B/cell.

- **`M-056` — Silent Hill / N64 Fog-Plane Horizon Culling ($z_{\max}$ Early Cluster Rejection)** (`foreplay-render::visbuf_pipeline`, `foreplay-render::noir_atmosphere` · `MPL-2.0`)
  - *Math Formulation:* Given exponential optical extinction $\sigma_t$ and perceptual extinction threshold $\epsilon = 1/255$, analytically compute exact opaque culling radius $z_{\text{cut}} = \frac{-\ln\epsilon}{\sigma_t}$ and inject it directly into `hiz_cull_pass1.wgsl` sphere-frustum rejection.
  - *Concrete Gain:* Automatically drops **50%–85% of distant `VeloCluster` geometry and lighting work** during atmospheric Noir rain, mist, ash storms, or deep underwater dives with **0 perceptual pixel difference**.

- **`M-057` — Dreamcast `4-Bit` Dual-Slope Normal Maps (`1 B/Texel` Micro-Relief)** (`foreplay-render` · `MPL-2.0`)
  - *Math Formulation:* Store tangent-space height slope $(h_u, h_v)$ quantized to signed `4-bit` nibbles (`[-7..+7]` per axis = **`1 B/texel`**!) and reconstruct normalized perturbation $\mathbf{n}_t = \text{normalize}(-s \cdot h_u, -s \cdot h_v, 1.0)$ inside registers via 1 `rsqrt`.
  - *Concrete Gain:* **4×–8× smaller than RGBA8/BC5 normal maps** (fitting inside `var<workgroup>` `64×64` micro-tiles!) while resisting channel cross-talk artifacts.

- **`M-058` — `4 KiB` Demoscene Tracker + `Klank`/`PMS` Zero-Sample Orchestra** (`foreplay-audio::procedural_synth`, `foreplay-audio::physical_metasound` · `MPL-2.0`)
  - *Math Formulation:* Represent adaptive multi-stem game scores as a compact `(note_pitch: u8, velocity_vel: u4, patch_id: u4, delta_ticks: varint)` pattern stream (`< 4 KiB` for a 4-minute interactive soundtrack!) driving `Klank` ZDF modal percussion, `PMS` waveguide strings/brass, and `Moan` choir formants.
  - *Concrete Gain:* Interactive, stems-reactive dynamic scoring (`imuse.rs`) that morphs tempo, instrument patina (`Wear`), and room reverb seamlessly in **`< 4 KiB` data + `0` streamed MP3/OGG buffers**.

---

## Part III (`M-059–M-088`): Deep Applied Physics & Graphics Math Leaps (`1,000×–100,000×` Over Brute Force)

### 3.1 Spherical Gaussians (`SG`), Zonal Harmonics (`ZH`) & Closed-Form Rendering (`M-059–M-066`)

- **`M-059` — Closed-Form Spherical Gaussian (`SG`) All-Frequency Lighting & Glossy Reflections (`12 B/Lobe`)** (`foreplay-render::lumen_zero`, `foreplay-render::megalights_substrate` · `MPL-2.0`)
  - *Math Formulation:* Encode area lights, environment sky lobes, occlusion cones, and warped GGX NDF lobes as 12-byte Spherical Gaussians $G(\mathbf{v}; \mathbf{p}, \lambda, \boldsymbol{\mu}) = \boldsymbol{\mu}\, e^{\lambda(\mathbf{v}\cdot\mathbf{p} - 1)}$. Their product is **another exact SG**:
    $$G_1 \cdot G_2 = G\!\left(\mathbf{v};\, \frac{\boldsymbol{\lambda}_m}{\|\boldsymbol{\lambda}_m\|},\, \|\boldsymbol{\lambda}_m\|,\, \boldsymbol{\mu}_1\boldsymbol{\mu}_2 e^{\|\boldsymbol{\lambda}_m\| - \lambda_1 - \lambda_2}\right), \quad \boldsymbol{\lambda}_m = \lambda_1\mathbf{p}_1 + \lambda_2\mathbf{p}_2$$
    and the hemispherical/spherical integral has an exact analytical closed form:
    $$\int_{S^2} G(\mathbf{v}; \mathbf{p}, \lambda, \boldsymbol{\mu})\, d\omega = 2\pi \boldsymbol{\mu}\, \frac{1 - e^{-2\lambda}}{\lambda}$$
  - *Concrete Gain:* Evaluates **all-frequency glossy area-light reflections and multi-bounce probe irradiance with `0` rays, `0` cubemap mips, and `0` Monte Carlo noise** in ~28 ALU ops/lobe (`100×–1,000×` faster than stochastic RT)!

- **`M-060` — Anisotropic Spherical Gaussians (`ASG`) for Brushed Metal, Hair & Velvet Highlights** (`foreplay-render::megalights_substrate` · `MPL-2.0`)
  - *Math Formulation:* Extend isotropic SGs with local orthonormal tangent basis $(\mathbf{x}, \mathbf{y}, \mathbf{z})$ and bandwidths $(\lambda, \mu)$:
    $$\text{ASG}(\mathbf{v}) = \max(\mathbf{v}\cdot\mathbf{z}, 0)\, \mathbf{c}\, \exp\!\left(-\lambda(\mathbf{v}\cdot\mathbf{x})^2 - \mu(\mathbf{v}\cdot\mathbf{y})^2\right)$$
    Convolve analytically against isotropic light SGs using Jacobian determinant warping around reflection axis $\mathbf{r}$.
  - *Concrete Gain:* Delivers crisp anisotropic sword/car-rim highlights, silk sheen, and Marschner hair glints analytically without importance-sampling variance.

- **`M-061` — Zonal Harmonics (`ZH3`) Probe Compression (`50%` Smaller Than L2 SH, Sharper Shadows)** (`foreplay-render::lumen_zero` · `MPL-2.0`)
  - *Math Formulation:* Rotate a zonal harmonic $Z(\mathbf{v}\cdot\boldsymbol{\omega}_0)$ aligned to dominant irradiance axis $\boldsymbol{\omega}_0$ combined with L1 linear directionality (`4` scalars/channel vs `9` for full L2 SH):
    $$L(\mathbf{n}) \approx c_0 + \mathbf{c}_1 \cdot \mathbf{n} + c_z \left(3(\mathbf{n}\cdot\boldsymbol{\omega}_0)^2 - 1\right)$$
  - *Concrete Gain:* Halves `LumenZero` radiance probe bandwidth (`12` floats -> `6` floats/probe) while eliminating classic SH ringing behind dark walls.

- **`M-062` — Linearly Transformed Cosines (`LTC`) Closed-Form Polygonal Area Lights** (`foreplay-render::megalights_substrate` · `MPL-2.0`)
  - *Math Formulation:* Warp GGX BRDF lobe $D_{\text{GGX}}$ into a clamped cosine distribution via a `3×3` inverse matrix $\mathbf{M}^{-1}(\alpha, \theta_v)$ (fitted symbolically via rational polynomials in roughness $\alpha$ and $\cos\theta_v$—eliminating the `64×64` LTC LUT texture!). Integrate over any clipped $N$-gon emitter edge loop via exact Stokes theorem:
    $$I = \frac{1}{2\pi} \sum_{k=0}^{N-1} \frac{\arccos(\mathbf{v}_k \cdot \mathbf{v}_{k+1})}{\|\mathbf{v}_k \times \mathbf{v}_{k+1}\|} \, \left((\mathbf{v}_k \times \mathbf{v}_{k+1}) \cdot \mathbf{n}\right)$$
  - *Concrete Gain:* Renders razor-clean neon billboards, stained-glass windows, and laser bars with **exact analytical variance-free speculars** at fixed cost regardless of polygon size.

- **`M-063` — Log-Space Spherical Exponentiated Soft Shadows (`0` Shadow Maps for Characters & Props)** (`foreplay-render` · `MPL-2.0`)
  - *Math Formulation:* Approximate scene blockers (capsule limbs, pillars, boulders) by bounding spheres $S_i(\mathbf{c}_i, r_i)$; accumulate analytical solid-angle cone occlusion in log-SG product space:
    $$V(\mathbf{p}, \boldsymbol{\omega}_L) \approx \exp\!\left(-\sum_{i \in \text{tile}} \kappa_i \exp\!\left(-\lambda_i \|\mathbf{d}_i \times \boldsymbol{\omega}_L\|^2\right)\right)$$
  - *Concrete Gain:* Generates buttery smooth soft character-to-ground and limb-to-torso shadows in **`0.05 ms` (`0` shadow map draws, `0` shadow aliasing)**!

- **`M-064` — Pegoraro-Parker Closed-Form Single-Scattering Volumetric Fog & Spotlight Cones** (`foreplay-render::noir_atmosphere` · `MPL-2.0`)
  - *Math Formulation:* Solve the exact airlight integral along ray segment $[t_0, t_1]$ toward a point/spot light at perpendicular distance $d$:
    $$L_{\text{air}} = \int_{t_0}^{t_1} \frac{\sigma_s \Phi\, e^{-\sigma_t(t + r(t))}}{4\pi r(t)^2}\, dt \approx \text{ChebyshevRational}(a, b, t_1) - \text{ChebyshevRational}(a, b, t_0)$$
  - *Concrete Gain:* Renders crisp atmospheric god-ray cones, car headlight beams, and volumetric streetlights in **`1` closed-form pass (`0` raymarch loops, `0` froxel temporal ghosting!)**.

- **`M-065` — Representative-Point Linear/Cylinder Specular With Microfacet Energy Normalization** (`foreplay-render::megalights_substrate` · `MPL-2.0`)
  - *Math Formulation:* Solve exact closest-point $\mathbf{p}^*$ on a line segment $\mathbf{a} + t(\mathbf{b}-\mathbf{a})$ minimizing angle to reflection ray $\mathbf{R}$ (`dot(R, d)` closed-form quadratic root) combined with Karis roughness widening $\alpha' = \text{clamp}(\alpha + \frac{r_{\text{tube}}}{2 d}, 0, 1)$ and solid-angle normalization $\frac{\alpha^2}{\alpha'^2}$.
  - *Concrete Gain:* Fluorescent tubes, lightsaber blades, and glowing trims illuminate glossy puddles without `1/r^2` aliasing singularities.

- **`M-066` — Kronecker $R_2$ / Owen-Scrambled Sobol Blue-Noise Sampling (`1` SPP Looks Like `16` SPP)** (`foreplay-render::wavefront_restir` · `MPL-2.0`)
  - *Math Formulation:* Drive stochastic samplers (`MegaLights`, `LumenZero`) with low-discrepancy plastic-constant $R_2$ lattice ($\alpha_1 = \phi_2^{-1}, \alpha_2 = \phi_2^{-2}$, $\phi_2^3 = \phi_2 + 1 \implies \phi_2 \approx 1.324717957$) XOR-ed per pixel with spatiotemporal void-and-cluster blue-noise rank offsets.
  - *Concrete Gain:* Pushes Monte Carlo estimation error strictly into high-frequency blue spectrum wiped effortlessly by 2×2 bilateral filters, multiplying effective sample rate by **`8×–16×`**.

---

### 3.2 Symplectic, Lie-Group & Exact Algebraic Physics Integrators (`M-067–M-074`)

- **`M-067` — Symplectic Yoshida 4th-Order & Störmer-Verlet Variational Integrators (`15–30 Hz` Stability)** (`foreplay-physics` · `MPL-2.0`)
  - *Math Formulation:* Replace energy-leaking semi-implicit Euler at high forces with Yoshida's time-reversible 4th-order symplectic composition (`w_1 = 1/(2 - 2^{1/3}), w_0 = -2^{1/3}/(2 - 2^{1/3})`), or 2nd-order discrete Euler-Lagrange variational step:
    $$\mathbf{q}_{n+1} = \mathbf{q}_n + \Delta t\,\mathbf{M}^{-1}\mathbf{p}_{n+1/2}, \quad \mathbf{p}_{n+1/2} = \mathbf{p}_n - \frac{\Delta t}{2}\nabla V(\mathbf{q}_n)$$
  - *Concrete Gain:* Conserves total energy + angular momentum cleanly down to **`15–30 Hz` macro-steps**, letting server/rollback physics skip **`4×–16×` substeps** without spring explosions (`#267` rollback!).

- **`M-068` — Lie-Group $SO(3)$ / $SE(3)$ Magnus Exponential Integrator (`Zero` Drift at `10,000 RPM`)** (`foreplay-physics::aerial_armor`, `foreplay-physics::vehicle` · `MPL-2.0`)
  - *Math Formulation:* Integrate body rotations directly on the Lie algebra $\mathfrak{so}(3)$ via 2nd-order Magnus expansion + closed-form Rodrigues exponential map:
    $$\boldsymbol{\Theta}_n = \Delta t\,\bar{\boldsymbol{\omega}} + \frac{\Delta t^2}{12}\left(\boldsymbol{\omega}_n \times \boldsymbol{\omega}_{n+1}\right), \qquad \mathbf{q}_{n+1} = \exp\!\left(\frac{1}{2}\boldsymbol{\Theta}_n\right) \otimes \mathbf{q}_n$$
  - *Concrete Gain:* Helicopter rotors, race car wheels, spinning projectiles, and tumbling space debris preserve exact inertia-ellipsoid Dzhanibekov/Poinsot motion with **zero quaternion skew or artificial gyro-damping**.

- **`M-069` — Exact Algebraic Continuous Time-of-Impact (`TOI`) via Safeguarded Cubic/Quartic Roots** (`foreplay-physics` · `MPL-2.0`)
  - *Math Formulation:* For linearly/angularly moving convex primitives `(A, B)`, bound rotational velocity displacement $r_{\max}\|\boldsymbol{\omega}\|$ and iterate conservative advancement using exact analytical closed-form quadratic/cubic root solutions along separating axis $\mathbf{n}(t)$ (`Descartes` sign-rule isolation + 2 Halley steps).
  - *Concrete Gain:* Guarantees **`0` tunneling** for Mach-5 railguns and `300 km/h` hypercars (`zendrive`) at a single `30/60 Hz` step (**`20×` fewer substeps** than blind CCD substepping!).

- **`M-070` — Augmented Vertex Block Descent (`AVBD`) Matrix-Free Parallel Solver** (`foreplay-physics::chaos_flesh_vehicles_fluids`, `foreplay-physics::destruction_cloth_crush` · `MPL-2.0`)
  - *Math Formulation:* Minimize incremental potential $\min_{\mathbf{x}} \frac{1}{2\Delta t^2}\|\mathbf{x} - \tilde{\mathbf{x}}\|_{\mathbf{M}}^2 + \sum_c \left(\boldsymbol{\lambda}_c^T \mathbf{C}_c(\mathbf{x}) + \frac{k_c}{2}\|\mathbf{C}_c(\mathbf{x})\|^2\right)$ vertex-by-vertex across graph-colored vertices using local `3×3` Hessian inversion (`30` FLOPs/vertex!) + adaptive dual-multiplier penalty ramping.
  - *Concrete Gain:* Solves **1000:1 mass-ratio crane cables, heavy tank treads, and stacked bridges cleanly in `4–8` colored GPU/SIMD passes** (`10×` faster convergence than XPBD on stiff stacks!).

- **`M-071` — Fast 30-FLOP Polar Decomposition (`3×3` SVD-Free Corotational FEM)** (`foreplay-physics::chaos_flesh_vehicles_fluids` · `MPL-2.0`)
  - *Math Formulation:* Extract exact rotational frame $\mathbf{R} \in SO(3)$ from deformation gradient $\mathbf{F}$ using Müller's quaternion Cayley-Hamilton fixed-point iteration (`3–4` iterations, completely branchless!):
    $$\boldsymbol{\omega} = \frac{\mathbf{r}_0 \times \mathbf{f}_0 + \mathbf{r}_1 \times \mathbf{f}_1 + \mathbf{r}_2 \times \mathbf{f}_2}{|\mathbf{r}_0\cdot\mathbf{f}_0 + \mathbf{r}_1\cdot\mathbf{f}_1 + \mathbf{r}_2\cdot\mathbf{f}_2| + \epsilon}, \qquad \mathbf{q} \leftarrow \text{normalize}\!\left(\exp(\boldsymbol{\omega}/2) \otimes \mathbf{q}\right)$$
  - *Concrete Gain:* Computes corotational hyperelastic flesh, car-body crumple, and rubber tires **`8×` faster than full `3×3` SVD** inside SIMD-8 / WGSL loops (`0` NaN singularities under element inversion!).

- **`M-072` — Incremental Potential Contact (`IPC`) Logarithmic Barrier (`Provably Zero Interpenetration`)** (`foreplay-physics::chaos_flesh_vehicles_fluids` · `MPL-2.0`)
  - *Math Formulation:* Replace penalty springs (which clip under tension) with smooth $C^2$ log-barrier energy diverging cleanly as clearance $d \to 0^+$:
    $$b(d; \hat{d}) = \begin{cases} -(d - \hat{d})^2 \ln(d / \hat{d}), & 0 < d < \hat{d} \\ 0, & d \ge \hat{d} \end{cases}$$
    paired with CCD step-size upper bound filtering.
  - *Concrete Gain:* Capes, armor plates, ropes, and hair strands **mathematically cannot tunnel or clip through bodies** at any impact velocity!

- **`M-073` — Subspace Projective Dynamics (`ADMM` Pre-Factored Cholesky Reuse)** (`foreplay-physics::destruction_cloth_crush` · `MPL-2.0`)
  - *Math Formulation:* Factorize constant system matrix $\mathbf{A} = \frac{\mathbf{M}}{\Delta t^2} + \sum_i w_i \mathbf{S}_i^T \mathbf{S}_i = \mathbf{L}\mathbf{L}^T$ **once** offline; at runtime alternate parallel local projection $\mathbf{p}_i = \text{Project}(\mathbf{F}_i)$ (`M-071`!) and two cached triangular solves $\mathbf{L}\mathbf{L}^T \mathbf{x} = \mathbf{b}$.
  - *Concrete Gain:* Runs **10,000-vertex soft bodies & cloth in `< 0.3 ms`** with unconditional stability even at massive stiffness.

- **`M-074` — Branchless SIMD-8 Analytical Capsule / Rounded-Box Closest-Point Kernels (`GJK-Free`)** (`foreplay-physics::rapier_backend`, `foreplay-core::simd_multiverse_cow` · `MPL-2.0`)
  - *Math Formulation:* Compute exact segment-segment closest parameters $(s, t) \in [0,1]^2$ via clamped Cramér projection in **22 branchless FMA/clamp ops** without `GJK` simplex iterations or heap allocations; evaluate 8 capsule-capsule or sphere-OBB pairs simultaneously in `f32x8`.
  - *Concrete Gain:* Cuts humanoid/ragdoll/character-controller narrowphase collision time by **`6×–12×`**.

---

### 3.3 Spectral / Modal Eigen-Physics, Fluids, Acoustics & Closed-Form Kinematics (`M-075–M-088`)

- **`M-075` — Unified Modal Eigen-Deformation & Modal Acoustic Synthesis ($K \Phi = M \Phi \Lambda$)** (`foreplay-polyamour`, `foreplay-physics`, `foreplay-audio` · `MPL-2.0`)
  - *Math Formulation:* Solve generalized sparse symmetric eigenproblem $K\phi_k = \omega_k^2 M \phi_k$ (`k = 1..16` lowest modes + `k = 17..48` audio spectrum modes) once per `PolyMesh`. At runtime, integrate scalar modal oscillators analytically (`0` FEA mesh solves!):
    $$\ddot{q}_k + 2\zeta_k\omega_k \dot{q}_k + \omega_k^2 q_k = \boldsymbol{\phi}_k^T \mathbf{f}_{\text{impact}}$$
    Vertex displacement $\Delta \mathbf{v} = \sum_{k=1}^{16} q_k \boldsymbol{\phi}_k$ bends the bridge/tree/sword visually while the **exact same impact impulse $\boldsymbol{\phi}_k^T \mathbf{f}$ excites `Klank`'s modal bank**!
  - *Concrete Gain:* Collapses `50,000` tetrahedral FEM DoFs down to **`16` floating-point oscillators (`3,000×` fewer DoFs)** AND guarantees **100% physically synchronized sight-and-sound resonance** (`0` WAV files!).

- **`M-076` — Spectral Stress Tensor Eigen-Cleavage for Real-Time Fracture** (`foreplay-physics::chaos_fracture`, `foreplay-polyamour::mesh_slicer` · `MPL-2.0`)
  - *Math Formulation:* Reconstruct Cauchy stress tensor inside the `16`-mode reduced basis as a tiny pre-computed linear sum $\boldsymbol{\sigma}(\mathbf{x}) = \sum_{k=1}^{16} q_k \mathbf{S}_k(\mathbf{x})$; extract max principal tensile stress $\sigma_1$ via analytical cubic Cardano eigenvalues (`3×3` symmetric diagonalization in `25` FLOPs!) and trigger `mesh_slicer` along the eigenvector plane $\mathbf{v}_1^\perp$ when $\sigma_1 > \sigma_{\text{yield}}$.
  - *Concrete Gain:* Produces realistic directional cracks radiating from exact impact stresses in **`< 0.05 ms`** instead of fragile Voronoi sphere hacks!

- **`M-077` — Workgroup-Resident Stockham Radix-4 FFT Ocean (`64×64` Spectral Waves in `16 KiB` SRAM)** (`foreplay-render::water` · `MPL-2.0`)
  - *Math Formulation:* Evaluate Phillips / JONSWAP directional ocean wave spectrum $\tilde{h}(\mathbf{k}, t) = \tilde{h}_0(\mathbf{k})e^{i\omega(\mathbf{k})t} + \tilde{h}_0^*(-\mathbf{k})e^{-i\omega(\mathbf{k})t}$ ($\omega(k) = \sqrt{gk}$) and run a 2D Stockham radix-4 FFT (`64×64` complex `f16` = **`16,384 B` exact fit inside WebGPU `var<workgroup>`!**) outputting height + choppiness Jacobian $\det(\mathbf{I} + \nabla\mathbf{D})$ for whitecap foam.
  - *Concrete Gain:* Generates **cinematic infinite tiled ocean waves in `0.08 ms` and `0` intermediate ping-pong VRAM passes**!

- **`M-078` — Jos Stam Unconditionally Stable Semi-Lagrangian + Vorticity Confinement Tile Fluids** (`foreplay-physics::chaos_flesh_vehicles_fluids`, `foreplay-render::weather_surface` · `MPL-2.0`)
  - *Math Formulation:* Advect velocity backward along characteristic $\mathbf{u}^{n+1}(\mathbf{x}) = \mathbf{u}^n(\mathbf{x} - \Delta t\,\mathbf{u}^n(\mathbf{x}))$, inject curl-restoring vorticity force $\mathbf{f}_{\text{conf}} = \epsilon_{\text{vort}} h \left(\frac{\nabla|\boldsymbol{\omega}|}{\|\nabla|\boldsymbol{\omega}|\|} \times \boldsymbol{\omega}\right)$, and project divergence inside a `32×32` SRAM tile (`8 KiB`).
  - *Concrete Gain:* Interactive vehicle exhaust, sword-slash smoke curls, and puddle splashes stay unconditionally stable at any framerate with **`0` grid memory spikes**.

- **`M-079` — Bit-Packed `D2Q9` / `D3Q19` Lattice-Boltzmann (`LBM`) Fluid & Wind Wake Inside Registers** (`foreplay-physics::chaos_flesh_vehicles_fluids` · `MPL-2.0`)
  - *Math Formulation:* Quantize BGK distribution populations $f_i = w_i \rho \left(1 + 3\mathbf{c}_i\cdot\mathbf{u} + \dots\right)$ as half-precision differences $\delta f_i = f_i - w_i$ (`18 B/cell` in `D2Q9`, single-step stream-and-collide with zero global linear solves!).
  - *Concrete Gain:* Produces genuine Kármán vortex streets behind missiles, spinning helicopter downwash, and swirling canyon wind currents directly from moving `VisBuffer`/depth silhouettes.

- **`M-080` — WKB / Eikonal Parallel Fast-Iterative (`FIM`) Acoustic Diffraction & Creeping Waves** (`foreplay-audio::acoustic_raytrace` · `MPL-2.0`)
  - *Math Formulation:* Solve the acoustic Eikonal equation $\|\nabla T(\mathbf{x})\| = \frac{1}{c(\mathbf{x})}$ over coarse `1 m` nav/SDF voxels via GPU active-list Fast Iterative Method (`FIM`), paired with Uniform Theory of Diffraction (`UTD`) Keller wedge attenuation around corner edges.
  - *Concrete Gain:* Footsteps, gunshots, and boss roars physically bend around corridors, stairwells, and pillars (`submariner`/`raingame` stealth perfection!) at **`< 0.1 ms`** (`0` stochastic acoustic ray variance!).

- **`M-081` — Closed-Form Analytical 2-Bone & 3-Bone Trigonometric IK + Exact Velocity Jacobian** (`foreplay-core::ik_motion` · `MPL-2.0`)
  - *Math Formulation:* Solve elbow/knee hinge angle strictly via clamped law of cosines $\cos\theta = \text{clamp}\!\left(\frac{l_1^2 + l_2^2 - d^2}{2 l_1 l_2}, -1, 1\right)$ + pole-plane Rodrigues alignment (`32` FLOPs, **0 iterations**), plus analytical inverse Jacobian $\dot{\boldsymbol{\theta}} = \mathbf{J}^T(\mathbf{J}\mathbf{J}^T + \lambda^2 \mathbf{I})^{-1}\dot{\mathbf{x}}$ for smooth foot-plant velocity continuity.
  - *Concrete Gain:* Vectorized `SIMD-8` execution solves **`8` character legs in `1` cycle (`50×` faster than iterative FABRIK)** with guaranteed zero jitter near full limb extension!

- **`M-082` — Closed-Form Critically Damped Spring & Quintic Inertialization (`Zero Framerate Drift`)** (`foreplay-core::camera_rig`, `foreplay-core::animation` · `MPL-2.0`)
  - *Math Formulation:* Evaluate exact continuous ODE solution $x(t+\Delta t) = e^{-\omega \Delta t}\left(c_1 + c_2 \Delta t\right) + x_{\text{target}}$ where $\omega = 2\ln(2)/T_{\text{half}}$, and blend animation transitions via analytical degree-5 Hermite decay $x(t) = A t^5 + B t^4 + C t^3 + v_0 t + x_0$ clamping identically to `0` at $t = T_{\text{blend}}$.
  - *Concrete Gain:* Camera recoil, UI springs, and animation transitions behave **bit-identically at `30 FPS`, `120 FPS`, or `1,000 FPS`** (`stereopolis::inertialize` perfected!).

- **`M-083` — Spectral Graph Laplacian Crowd Flow & Influence Diffusion ($O(1)$ Multi-Agent Steering)** (`foreplay-ai::flow_lane`, `foreplay-core::navigation` · `MPL-2.0`)
  - *Math Formulation:* Compute the lowest $K=24$ eigenvectors $\Psi$ and eigenvalues $\Lambda$ of the level navigation graph's symmetric normalized Laplacian $\mathbf{L}_{\text{sym}} = \mathbf{I} - \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}$ once at cook time; diffuse any tactical threat, scent, or shelter desirability vector $\mathbf{u}_0$ across 10 km² instantaneously:
    $$\mathbf{u}(t) = \Psi \, e^{-\Lambda t}\, (\Psi^T \mathbf{u}_0)$$
  - *Concrete Gain:* Replaces 5,000 individual A* path queries per frame with a single **24-float spectral dot product per nav polygon (`100×` faster crowd intelligence!)**.

- **`M-084` — Chebyshev Spectral Differentiation & DCT Hydraulic Terrain/River Erosion** (`foreplay-polyamour`, `foreplay-core::tilemap_terrain` · `MPL-2.0`)
  - *Math Formulation:* Compute terrain slopes $\nabla h$ and curvature Laplacian $\nabla^2 h$ in 2D `DCT` cosine space ($D_x \leftrightarrow -k_x \sin$) rather than noisy 3×3 finite differences, eliminating grid-axis alignment bias on river meanders and cliff gullies.
  - *Concrete Gain:* Generates natural dendritic river canyons and mountain ridges at **`10×` faster convergence** with zero chessboard erosion artifacts.

- **`M-085` — Dual-Lobe Cornette-Shanks / Draine Multiple-Scattering Fog & Cloud Phase Function** (`foreplay-render::noir_atmosphere`, `foreplay-render::celestial` · `MPL-2.0`)
  - *Math Formulation:* Approximate Mie water-droplet forward diffraction + backward glory halo cleanly with analytical algebraic blend $P_{\text{Draine}}(\mu; g, \alpha) = \frac{1}{4\pi}\frac{1-g^2}{(1+g^2-2g\mu)^{3/2}}\frac{1 + \alpha \mu^2}{1 + \alpha(1+2g^2)/3}$.
  - *Concrete Gain:* Renders authentic silver-lining clouds, headlight mist halos, and wet-night streetlamp blooms with **`0` 3D Mie LUT fetches**.

- **`M-086` — Bishop Parallel-Transport Kirchhoff Elastic Rods (`Hair, Whips, Cables & Fishing Lines`)** (`foreplay-physics`, `foreplay-render::lumen_vsm_hair_volumes` · `MPL-2.0`)
  - *Math Formulation:* Parameterize slender 1D strands strictly by centerline vertices $\mathbf{x}_i$ + scalar edge material twist angle $\theta_i$ relative to minimal-twist Bishop parallel-transport frame (`1` quaternion rotation transport per edge), avoiding gimbal lock when strands point straight up!
  - *Concrete Gain:* Simulates curly hair, taut grappling ropes, whips, and high-voltage cables at **`4×` fewer DoFs than rigid-link chains** with physically accurate twist-to-loop buckling!

- **`M-087` — Conformal Joukowsky Airfoil & Kelvin Ship-Wake Potential Flow (`Aerial` + `Boat` Physics)** (`foreplay-physics::aerial_armor`, `foreplay-render::water` · `MPL-2.0`)
  - *Math Formulation:* Evaluate analytical 2D complex potential $W(z) = U_\infty(z + a^2/z) + \frac{i\Gamma}{2\pi}\ln z$ mapped via conformal Joukowsky transformation $\zeta = z + c^2/z$ for instant airfoil pressure/stall lift, and evaluate stationary phase Kelvin ship-wake wave patterns within the exact $\arcsin(1/3) = 19.471^\circ$ cusp envelope.
  - *Concrete Gain:* Delivers crisp glider/jet aerodynamics (`planecrash2`) and physically unmistakable boat V-wakes (`submariner` / `suprasurfer`) in **`20` FLOPs** with zero volumetric grid solves!

- **`M-088` — Gauss-Map Hill-Climbing & Cached Simplex `O(1)` Warm-Started `GJK + EPA`** (`foreplay-physics::trimesh_convex` · `MPL-2.0`)
  - *Math Formulation:* Store previous-frame contact separating axis $\mathbf{d}_{t-1}$ and closest vertex ID `v_hint`; compute support function $S_A(\mathbf{d})$ via hill-climbing over half-edge vertex adjacency on the convex Gauss map rather than scanning all $V$ vertices.
  - *Concrete Gain:* Resolves `1,000`-vertex convex-polyhedron collisions in **`2–3` local edge hops (`O(1)` amortized)** regardless of mesh density!

---

## Part IV (`M-089–M-116`): Information-Theoretic Compression, Zero-Entropy Codecs & Hardware Sympathy

### 4.1 Register-Resident Entropy Codecs, Optimal Quantization & Mesh Topology (`M-089–M-100`)

- **`M-089` — Interleaved 32-Lane Register-Resident `rANS` / `tANS` GPU Decompression (`500+ GB/s`)** (`foreplay-render`, `foreplay-export` · `MPL-2.0` / `GPL-3.0-only`)
  - *Math Formulation:* Encode quantized meshlets, `.fntc` latents, and `VAT` poses into 32 interleaved Asymmetric Numeral Systems (`rANS`) state streams (`state[lane]`, one per GPU subgroup thread!). Each thread decodes symbol $s = \text{cum\_inv}(state \mathbin{\&} (M-1))$ and renormalizes via branchless `select(state, (state << 16) | read_u16(), state < L)` directly inside shader registers.
  - *Concrete Gain:* Streams compressed geometry/latents over PCIe/DRAM at **`3×–5×` higher effective bandwidth (`500+ GB/s` decode throughput on GPU)** with **zero CPU decompression staging**.

- **`M-090` — Spherical Fibonacci Lattice Quantization (`16-Bit` Unit Normals With `< 0.005°` Max Error)** (`foreplay-render::vram_lean`, `foreplay-polyamour` · `MPL-2.0`)
  - *Math Formulation:* Replace `[i8; 2]` octahedral normals (`~0.7°` corner error) with `u16` index $i \in [0, 65535]$ along an equal-area golden-spiral lattice ($N = 65536$):
    $$z_i = 1 - \frac{2i + 1}{N}, \qquad r_i = \sqrt{1 - z_i^2}, \qquad \phi_i = 2\pi \cdot \text{frac}(i \cdot \varphi^{-1})$$
    Encode via $O(1)$ Keinert et al. spherical zone projection (`2` lattice inverse candidates); decode in **`6` FMAs**!
  - *Concrete Gain:* Delivers **`3×–6×` tighter angular normal precision (`< 0.005°` error)** in the exact same `2 B` footprint—eliminating banding on mirror car-paint and wet asphalt reflections!

- **`M-091` — Smallest-Three `29-Bit` / `32-Bit` Sine-Mapped Quaternion Compression** (`foreplay-assets::acl_mutable`, `foreplay-net` · `MPL-2.0`)
  - *Math Formulation:* Store 2-bit index of maximum absolute component $|q_k| \ge 0.5$ (`k \in \{0..3\}`), normalize sign so $q_k > 0$, and quantize the remaining 3 components $\in [-\frac{\sqrt{2}}{2}, \frac{\sqrt{2}}{2}]$ via nonlinear $\arcsin$-warped `10-bit` integers (`32 bits` total = `4 B` vs `16 B` `Quat`!).
  - *Concrete Gain:* Compresses skeletal animation keyframes (`ACL`) and network orientation packets by **`4×` (`< 0.04°` max error)** with 1 `sqrt` decode.

- **`M-092` — Integer-Reversible CDF `5/3` & `9/7` Lifting Wavelet Zero-Trees (`SPIHT`)** (`foreplay-render`, `foreplay-player` · `MPL-2.0`)
  - *Math Formulation:* Transform heightfields, light-probes, and material residual maps in-place via integer-lifting Haar / Le Gall `5/3` wavelets:
    $$d_i \leftarrow x_{2i+1} - \lfloor (x_{2i} + x_{2i+2})/2 \rfloor, \qquad s_i \leftarrow x_{2i} + \lfloor (d_{i-1} + d_i + 2)/4 \rfloor$$
    Pack bitplanes in descending significance order (`SPIHT` zero-trees) for progressive coarse-to-4K refinement.
  - *Concrete Gain:* One single bitstream supports `64×64` instant boot (`< 2 ms`) AND lossless/near-lossless `4K` refinement via HTTP `206` range streaming (`#204` `range_streamer.rs`!).

- **`M-093` — Topological Parallelogram Mesh Vertex Prediction + ZigZag Varint (`3–5 B/Vert` Wire Size)** (`foreplay-polyamour`, `foreplay-export` · `MPL-2.0` / `GPL-3.0-only`)
  - *Math Formulation:* Walk meshlet triangles in edge-breaker order; predict every newly discovered vertex $D$ from its across-edge triangle $(A, B, C)$ via parallelogram rule $\hat{\mathbf{v}}_D = \mathbf{v}_A + \mathbf{v}_B - \mathbf{v}_C$, storing only tiny integer residuals $\Delta \mathbf{v} = \mathbf{v}_D - \hat{\mathbf{v}}_D$ entropy-coded with `rANS`.
  - *Concrete Gain:* Shrinks 16-bit local vertex positions + UVs down to **`3–5 bytes/vertex`** on disk/network (`10×–16×` smaller than `48 B` standard meshes!).

- **`M-094` — Rossignac Edgebreaker `CLERS` Topology Encoding (`1.8 Bits/Triangle` Pure Meshlet Connectivity)** (`foreplay-polyamour`, `foreplay-render` · `MPL-2.0`)
  - *Math Formulation:* Encode arbitrary manifold meshlet triangle strips (`<= 128` tris) as a stream of 5 opcodes `C` (`0`, 1 bit!), `L` (`110`), `E` (`111`), `R` (`101`), `S` (`100`) averaging **`<= 1.8 bits/triangle`** (`~29 bytes` for an entire 128-tri meshlet!). Decode in parallel inside `var<workgroup>`.
  - *Concrete Gain:* Replaces `3 × 16-bit = 48 bits/tri` (`768 B/meshlet`) or `96 bits/tri` index buffers with **`29 B/meshlet` (`26×–53×` smaller index buffers!)**.

- **`M-095` — Hermite Dead-Reckoning Residual Coding (`foreplay-net` `10×` Packet Compression)** (`foreplay-net` · `MPL-2.0`)
  - *Math Formulation:* Both client and server integrate deterministic cubic Hermite extrapolation $\hat{\mathbf{p}}(t)$ from last acknowledged velocity/acceleration; wire packets carry only dead-band-quantized error $\mathbf{e} = Q(\mathbf{p} - \hat{\mathbf{p}})$ compressed with zero-run bitmasks (`0` bytes sent for smoothly coasting entities!).
  - *Concrete Gain:* Cuts multiplayer state bandwidth for `200`-player worlds by **`8×–15×`** without rubber-banding.

- **`M-096` — Symmetry-Merged Sparse Voxel `DAG` (`SSVDAG`: `16K³` Destructible Worlds in `< 8 MB`)** (`foreplay-core::sdf_caves`, `foreplay-render` · `MPL-2.0`)
  - *Math Formulation:* Deduplicate identical $2\times 2\times 2$ voxel octree subtrees across the entire world *up to the 48 symmetries of the cube* ($O_h$ axis-mirror + permutation tags encoded in 6-bit child pointer metadata) using bottom-up Merkle hashing.
  - *Concrete Gain:* Stores a **`16,384³` voxel geometry grid (`4.4 trillion` voxels) inside `< 8 MB` of GPU memory**, ray-marched directly in WGSL with zero triangle mesher needed!

- **`M-097` — `BitNet b1.58` Base-243 Packed Ternary (`5` Trits per `Byte`) for `Soma` AI & `.fntc`** (`foreplay-ai`, `foreplay-render` · `MPL-2.0`)
  - *Math Formulation:* Because $3^5 = 243 \le 255$, pack **5 ternary weights** $w_k \in \{-1, 0, +1\}$ into **one single `u8`** (`1.6 bits/weight`), decoding on GPU via constant modular arithmetic or `243`-entry `i8x5` LUT in `var<workgroup>` (`243 × 4 B = 972 B`!) and executing MACs strictly with `add/sub` (`0` floating multiplies!).
  - *Concrete Gain:* Fits a 2M-parameter `Soma` tactical NPC brain inside **`400 KB`** executing in `< 0.15 ms` on integrated GPUs!

- **`M-098` — `MXFP4` Micro-Float Block Quantization (`4.25 Bits/Scalar` Shared `E8M0` Exponent)** (`foreplay-render::ntc`, `foreplay-render::lumen_zero` · `MPL-2.0`)
  - *Math Formulation:* Group 32 scalars (`.fntc` weights, 3DGS SH bands, `LumenZero` radiance probes) with one shared `u8` power-of-two exponent $2^{e-127}$, storing each scalar in `4-bit` FP4 (`1 sign + 2 exp + 1 mantissa`) unpacked via `bit-shift + sign-mask` in 3 ops.
  - *Concrete Gain:* Shrinks FP16 storage by **`3.76×`** with virtually zero SNR loss across dynamic ranges spanning `10^-6` to `10^+6`.

- **`M-099` — Motion-Compensated Temporal Laplacian Residuals (`Video-Codec B-Frame Math` for GI & Impostors)** (`foreplay-render::lumen_zero`, `foreplay-render::neural_microframe` · `MPL-2.0`)
  - *Math Formulation:* Reproject previous-frame GI irradiance or radiance-cache probe grid along motion/camera transform, compute quantized innovation $\Delta I = Q(I_t - \tilde{I}_{t-1})$, and broadcast only non-zero `4×4` innovation blocks (`XOR` bit-plane sparse mask).
  - *Concrete Gain:* Cuts GI/reflection temporal update bandwidth by **`5×–12×`** over full-grid refreshes.

- **`M-100` — Integer-Reversible `YCoCg-R` Opponent Color Lifting (`2×` Perceptual Fidelity per Bit)** (`foreplay-render`, `foreplay-export` · `MPL-2.0` / `GPL-3.0-only`)
  - *Math Formulation:* Transform linear/gamma RGB channels losslessly via bit-exact integer lifting before quantization:
    $$Co = R - B, \quad t = B + \lfloor Co / 2 \rfloor, \quad Cg = G - t, \quad Y = t + \lfloor Cg / 2 \rfloor$$
    Allocate `6–8 bits` to luminance $Y$ and only `3–4 bits` to chrominance $(Co, Cg)$ matching human retinal cone ratios.
  - *Concrete Gain:* Delivers **`+3–4 dB` perceptual PSNR / SSIM** at identical bitrates across `.fntc`, 3DGS splats, impostors, and frame-buffer history!

---

### 4.2 Hardware Sympathy, Cache Geometry & Compiler Rate-Distortion (`M-101–M-116`)

- **`M-101` — Pre-Trained Static `.fscn` Dictionary Entropy Codec (`< 400 B` Full Scene Payloads)** (`foreplay-ir`, `foreplay-export` · `MPL-2.0` / `GPL-3.0-only`)
  - *Math Formulation:* Pre-train a shared `16 KiB` FSE/Zstd dictionary over Foreplay's 63 `ClassDB` node types, common TRS defaults, and tag strings; delta-encode scenes against archetype canonical defaults + static Huffman AST coding.
  - *Concrete Gain:* Compresses playable `.fscn` level files from `80 KB` JSON down to **`< 400 bytes`**—fitting inside an entire URL hash fragment or single UDP datagram!

- **`M-102` — Psychovisual Contrast-Sensitivity (`CSF`) & JND Bit Allocator** (`foreplay-export`, `foreplay-verifier` · `GPL-3.0-only`)
  - *Math Formulation:* Weight compression error by the Mannos-Sakrison spatial Contrast Sensitivity Function $A(f) = 2.6(0.0192 + 0.114 f)e^{-(0.114 f)^{1.1}}$ plus local luminance Weber masking $\Delta L_{\text{JND}}(L)$ during offline distillation.
  - *Concrete Gain:* Saves **`30%–50%` bits** in high-noise rocky/foliage regions where human vision cannot perceive quantization noise, investing those bits into clean skin/metal gradients!

- **`M-103` — Conflict-Free Subgroup Wave-Shuffle Prefix-Sum & Ballot Compaction (`enable subgroups;`)** (`foreplay-render::visbuf_pipeline`, `foreplay-render::gpu_visbuf_3dgs_sr` · `MPL-2.0`)
  - *Math Formulation:* Replace shared-memory atomic contention during cluster culling, BVH ray scheduling, and 3DGS binning with hardware wave intrinsics:
    `let mask = subgroupBallot(alive); let offset = subgroupBallotExclusiveBitCount(mask);`
    emitting 1 single `atomicAdd` per entire 32/64-thread warp instead of 32 serialized atomics!
  - *Concrete Gain:* Cuts GPU atomic contention by **`32×–64×`** across Apple Silicon, AMD RDNA, and NVIDIA architectures.

- **`M-104` — `AoSoA-8` / `AoSoA-16` Cache-Line Swizzled ECS & Particle Memory Blocks** (`foreplay-core::simd_multiverse_cow`, `foreplay-physics` · `MPL-2.0`)
  - *Math Formulation:* Store entity/particle arrays in 256-byte cache-aligned blocks of 8 entities: `[x0..x7, y0..y7, z0..z7, qx0..qx7, ...]` so one AVX2/NEON load fills all vector lanes immediately AND adjacent GPU threads read coalesced 128-byte cache lines with `0` stride waste.
  - *Concrete Gain:* Achieves **100% SIMD lane occupancy + 100% cache-line utilization** (`100k` hierarchy transforms in `< 0.18 ms`).

- **`M-105` — Implicit Pointerless `van Emde Boas` / Heap-Indexed `Cwbvh8` Layout** (`foreplay-render::cwbvh_batch_ray` · `MPL-2.0`)
  - *Math Formulation:* Pack 8-wide BVH trees in recursive `van Emde Boas` (vEB) cache-oblivious order or pointerless BFS blocks where child offset derives implicitly from parent index + 8-bit `child_mask` popcount (`countOneBits`).
  - *Concrete Gain:* Saves `16–24 B/node` and guarantees optimal L1/L2 prefetching at every tree depth without tuning for hardware cache size!

- **`M-106` — `14-Byte` Ultra-Quantized 3D Gaussian Splats (`17.7×` Smaller Than Standard `.ply`)** (`foreplay-render::gpu_visbuf_3dgs_sr` · `MPL-2.0`)
  - *Math Formulation:* Pack each 3D Gaussian into **`14 bytes`** (`7` `u16` words vs `248 B` standard PLY):
    - `pos`: `3 × f16` (`6 B`, chunk-local bounds)
    - `log_scale`: `3 × u8` (`3 B`, log-domain scale `exp(s)`)
    - `rot`: `2 B` Fibonacci axis + `1 B` twist angle (`3 B`)
    - `color + opacity`: `1 × u16` (`YCoCg-R` quantized `6b Y + 3b Co + 3b Cg + 4b α`, or `u8` RVQ palette index + `u8` α = `2 B`)!
  - *Concrete Gain:* **5,000,000 photoreal 3DGS splats drop from `1.24 GB` to `70 MB`** (`17.7×` smaller!), sorting and rasterizing inside `2×–4×` higher cache efficiency.

- **`M-107` — Morton-Sorted Residual Vector Quantization (`RVQ-256`) for Radiance Probes & Crowd Clips** (`foreplay-render`, `foreplay-assets` · `MPL-2.0`)
  - *Math Formulation:* Order probes along a 3D Morton curve, factor vectors $\mathbf{v} \approx \mathbf{C}_1[i_1] + \mathbf{C}_2[i_2]$ across two tiny `256`-entry codebooks (`2 B` total per probe!) cached directly inside `var<workgroup>`.
  - *Concrete Gain:* Compresses 9-band RGB SH radiance fields (`108 B/probe`) down to **`2 B/probe` (`54×` smaller!)** with smooth spatial interpolation.

- **`M-108` — Branchless `4-Byte` Delta-XOR Bitstream Input & Telemetry Codec (`1-Hour Match < 150 KB`)** (`foreplay-net`, `foreplay-verifier` · `MPL-2.0` / `GPL-3.0-only`)
  - *Math Formulation:* Pack per-tick player state `[stick_u8, aim_dx_i6, aim_dy_i6, buttons_u12]` (`32 bits`) and XOR consecutive frames followed by zero-run byte compression.
  - *Concrete Gain:* Enables full bit-exact 60 Hz match verification (`#315`) in **`< 150 KB/hour`**!

- **`M-109` — Virtual-Memory Mirror Ring Buffer (`mmap` Double-Mapped Zero-Branch Wraparound)** (`foreplay-platform` · `MPL-2.0`)
  - *Math Formulation:* Allocate anonymous/SexOS shared memory page region of size $S = 2^k \cdot 4096$ and map it consecutively at virtual addresses `VA` and `VA + S`. Any slice `[head .. head + len]` reads/writes contiguously without wraparound branching or split scatter-gather copies.
  - *Concrete Gain:* Eliminates ring-buffer edge branches inside `cpal` audio, `UsermodeHidRing`, and lock-free `SPSC` telemetry queues.

- **`M-110` — `2-Bit/Voxel` XOR-Filter / Spatial Bloom Occupancy Accelerator** (`foreplay-render::lumen_zero`, `foreplay-physics` · `MPL-2.0`)
  - *Math Formulation:* Maintain a hierarchical `2-bit/cell` spatial occupancy bitmask (`Empty / Thin / Solid / Portal`) in GPU SRAM (`64×64×64` bits = `32 KiB`!). Raymarchers step empty 8×8×8 macro-blocks in 1 integer bit-test (`tzcnt` / `firstTrailingBit`) before ever reading a BVH node!
  - *Concrete Gain:* Skips **`85%–95%` of empty-air ray traversal steps** in `LumenZero` and `sdf_caves`.

- **`M-111` — In-Place Eklundh / Stockham Workgroup Transpose & Bit-Reversal (`0` Scratch Memory)** (`foreplay-render` · `MPL-2.0`)
  - *Math Formulation:* Execute out-of-place-free $N\times N$ matrix transpose via diagonal/XOR bank-conflict-free indexing `shared[y][x ^ y]` inside `var<workgroup>`.
  - *Concrete Gain:* Eliminates bank-conflict stalls (`32×` SRAM serialization) on GPU FFTs, radix histograms, and `AoS <-> AoSoA` conversions!

- **`M-112` — 2D Sub-Packed Frame-Graph Resource Aliasing (`< 16 MB` Full 1080p Frame Transient VRAM)** (`foreplay-render::vram_lean` · `MPL-2.0`)
  - *Math Formulation:* Upgrade `TransientVramAliaser` from 1D linear heap offsets to exact 2D interval-graph rectangle packing over shared `R32Uint` / storage image heaps + lossless DCC color-metadata clearing.
  - *Concrete Gain:* Runs an entire 1080p `VisBuffer + HiZ + VSM + ReSTIR + ForeplaySR` pipeline inside **`< 16 MB` of transient VRAM** (fitting inside Xbox Series S / Steam Deck / browser memory caps with zero OOM!).

- **`M-113` — Global BLAKE3 Merkle Hash-Consing Across `.sexpkg-zero` Equation Pools** (`foreplay-export::sexpkg_zero` · `GPL-3.0-only`)
  - *Math Formulation:* Canonicalize ASTs (alpha-rename variables, sort commutative terms, normalize signs) before hashing all KAN coefficients, SG light profiles, Edgebreaker opcodes, and `Klank` modal spectra into one global constant pool.
  - *Concrete Gain:* Cuts duplicate constant tables across multi-biome open worlds by **`40%–75%`** automatically.

- **`M-114` — Global Rate-Distortion Lagrange Optimizer ($\min \sum D_i + \lambda \sum R_i$) Over Asset Tiers** (`foreplay-export::impossible_port_transcoder` · `GPL-3.0-only`)
  - *Math Formulation:* Given an arbitrary byte budget $R_{\max}$ (`64 KiB` WebGPU, `128 MB` thin stream, `2 GB` Steam Deck), sweep Lagrange multiplier $\lambda$ via bisection over convex Pareto curves `(Symbolic, N64-Combiner, KAN-2KB, FNTC-12KB, QTT)` per material and `(Edgebreaker-Meshlet, VU1-Spline, Octahedral-Impostor)` per mesh until $\sum R_i(\lambda) \le R_{\max}$ with minimum perceptual SSIM/FLIP loss $\sum D_i$!
  - *Concrete Gain:* **Automates optimal "Impossible Ports" compression mathematically**—zero manual artist guesswork!

- **`M-115` — Packed `FP16x2` (`unpack2x16float`) & `dot4I8Packed` Hardware Register Arithmetic** (`foreplay-render`, `foreplay-ai` · `MPL-2.0`)
  - *Math Formulation:* Pack all KAN weights, Chebyshev polynomial coeffs, `ZH3` probes, and quantized `Soma` activations into `u32` pairs/quads and strictly execute inner loops using `fma(vec2<f32>, vec2<f32>, vec2<f32>)` and WGSL `dot4I8Packed(a, b)` integer tensor instructions.
  - *Concrete Gain:* Multiplies effective GPU compute throughput by **`2×–4×`** across Metal, Vulkan, DX12, and WebGPU without needing vendor-locked Tensor Core intrinsics!

- **`M-116` — Static Interval-Bound Arena Memory Prover (`Compile-Time 0-Alloc Proof`)** (`foreplay-verifier::zero_alloc_gate`, `foreplay-core` · `GPL-3.0-only` / `MPL-2.0`)
  - *Math Formulation:* Compute exact static worst-case byte ceiling $B_{\max}$ across every `RenderGraph`, `PhysicsIsland`, and `AudioDspGraph` node via abstract interval interpretation over bounded entity counts; enforce `arena_used <= B_max` at boot with **zero runtime `malloc` calls ever**.
  - *Concrete Gain:* Upgrades runtime `CountingAllocator` testing (`#191`) with formal compile-time memory safety!

---

## Part V: Project TMEM-Zero — The Pure-Math Engine Overhaul Plan

> **Mandate:** Treat [console_magic.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/console_magic.rs) and [ntc.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/ntc.rs) as **Gen-1 prototypes**. Execute a disciplined **5-Wave Overhaul (`Lab Wave Z-0` -> `Z-4`)** paired with the **TMEM-Zero 32 KiB Challenge** and a **Strict A/B Graduation Gate**: **any experimental math path that proves `>= 100×` (up to `100,000×+`) `Bytes × Nanoseconds` efficiency while holding `SSIM >= 0.97` automatically replaces the legacy path as Foreplay's default V3 engine!**

### Measured progress

[Five fresh GPU reports](temple-gpu/README.md) cover 40 views each from 256 × 144 through 1920 × 1080, including both partial tile edges at 257 × 145. The Full32 kernel uses all six banks in one 32,768-byte workgroup. That limit covers workgroup variables. Storage inputs, shader code, registers, output buffers, and the fallback's extra 48 bytes per pixel are outside it.

| Gate | Observed result | Scope |
|---|---|---|
| Image comparison | Minimum SSIM 0.99954575, peak mean FLIP 0.008532, no temporal spikes | Each packed path against a higher-precision implementation of the same scene |
| Cross-backend comparison | All 90 image pairs within two channel steps, maximum audio sample difference 2.98 × 10⁻⁸ | Metal, MoltenVK and browser WebGPU on one Apple M5 |
| Replay | 1,000 steps × eight fields agree | Native ARM64, [emulated x86-64](../../scripts/temple_lockstep/README.md) and the three GPU paths, restricted to fixed-point movement and collisions |
| Physics, audio and allocation | [CCD](../../crates/foreplay-verifier/tests/temple_ccd.rs), [cape clearance](../../crates/foreplay-verifier/tests/temple_clearance.rs), [finite-element modal audio](../../crates/foreplay-verifier/tests/temple_audio.rs) and [allocation](../../crates/foreplay-verifier/tests/tmem_allocations.rs) regression tests | These fixtures exercise their listed systems individually |
| Source materials | The [four held-out fits](../../crates/foreplay-export/examples/coastal_distill/README.md) range from 0.21628 to 0.61719 RGB SSIM | Fine texture reconstruction falls below the target |
| Composite efficiency | 1.526–2.423× for Full32 against the 70,836-byte procedural reference | Below the 100× threshold. No default promotion |

The figures and bank contents in the design tables below are targets. Use the linked tests, manifests and timings when assessing the current implementation.

### 5.1 Workspace Architecture & License-Safe Lab Isolation

| Layer | Crate / Module Home | License | Responsibility in Project TMEM-Zero |
| :--- | :--- | :---: | :--- |
| **Offline Distillers & Search Lab** | `foreplay-export` (`impossible_port_transcoder.rs`) + `foreplay-math-lab` (new offline lab binaries) + `foreplay-harness` (`feel_autotuner.rs`) | `GPL-3.0-only` | Runs `PySR`/GP symbolic regression, `egg` e-graph saturation, Chebyshev/Rational-KAN AdamW trainers, Tensor-Train SVD, Koopman eigensolvers, `KΦ = MΦΛ` modal extractors, `rANS`/Edgebreaker packers, and `RD-Opt` Lagrange sweep. |
| **Runtime Math Kernels** | `foreplay-render` (`console_magic.rs`, `ntc.rs`, `vram_lean.rs`, `lumen_zero.rs`, `bobbin_jit.rs`, `water.rs`), `foreplay-core`, `foreplay-physics`, `foreplay-polyamour`, `foreplay-audio`, `foreplay-net`, `foreplay-ai` | `MPL-2.0` | Executes zero-alloc pure-math decoders (`PGA` Motors, Remez/bit-cast transcendentals, Chebyshev-KAN Clenshaw kernels, N64 2-cycle combiners, `SG`/`ZH3`/`LTC`, `VU1` Bézier amplification, Stockham workgroup FFT, Yoshida-4/Magnus/AVBD, unified `16`-mode FEM + `Klank` synthesis, `rANS` WGSL decode). |
| **A/B Verification Gate** | `foreplay-verifier` (`scorecard.rs`, `zero_alloc_gate.rs`, `perceptual.rs` bridge) | `GPL-3.0-only` | Enforces automated hardware `wgpu` SSIM/FLIP (`>= 0.97` / `<= 0.05`), energy drift (`<= 1e-4`), zero-alloc release checks, and computes Composite Efficiency Index (`CEI`) before graduating any candidate to V3 default. |

---

### 5.2 Five Concrete Multi-Wave Lab Execution Phases (`Lab Wave Z-0` through `Z-4`)

#### Lab Wave `Z-0`: Micro-Algebra & Hardware Sympathy Bedrock
*Scope:* `M-043`, `M-044`, `M-045`, `M-046`, `M-089`, `M-090`, `M-100`, `M-103`, `M-104`, `M-115`  
*Target Crates:* `foreplay-core`, `foreplay-render` (`vram_lean.rs`, `bobbin_jit.rs`), `foreplay-polyamour`

- **Exact Core Equations Implemented:**
  1. **8-Float `PGA` Motor (`32 B` replacing `64 B` `Mat4`):**
     $$M = (s, e_{23}, e_{31}, e_{12} \;|\; e_{01}, e_{02}, e_{03}, e_{0123}), \qquad X' = M X \widetilde{M}$$
  2. **Fibonacci Lattice `u16` Unit Normal (`< 0.005°` in `2 B`):**
     $$z_i = 1 - \frac{2i + 1}{65536}, \quad \phi_i = 2\pi \cdot \text{frac}(i \cdot 0.61803398875), \quad \mathbf{n}_i = (\sqrt{1-z_i^2}\cos\phi_i, \sqrt{1-z_i^2}\sin\phi_i, z_i)$$
  3. **Bit-Cast Transcendentals (`fast_log2`/`fast_exp2`/`fast_pow`) & `YCoCg-R` Reversible Color Lifting** compiled into shared `foreplay_math.wgsl` + SIMD `wide`/`f32x8` intrinsics.
  4. **32-Lane Subgroup `rANS` WGSL Decoder + `AoSoA-8` ECS Layout.**
- **Exit Gate:** `100k` transform propagation `< 0.18 ms`; normal compression error `3×` lower than `[i8; 2]` at identical `2 B` footprint; subgroup `rANS` decode `>= 400 GB/s` on Metal/Vulkan compute.

#### Lab Wave `Z-1`: Symbolic & KAN Material Revolution (`12.28 KiB` `.fntc` -> `192 B` / `2.4 KiB` + N64 TMEM Combiner)
*Scope:* `M-001`–`M-003`, `M-006`, `M-008`, `M-010`, `M-011`, `M-013`, `M-014`, `M-021`, `M-029`, `M-030`, `M-042`, `M-048`, `M-051`, `M-057`  
*Target Crates:* `foreplay-render` (`console_magic.rs`, `ntc.rs`, `celestial.rs`), `foreplay-export` (`impossible_port_transcoder.rs`)

- **Exact Core Equations Implemented:**
  1. **Symbolic PBR Distiller -> `egg` E-Graph Optimizer -> WGSL FMA:**
     $$f_{\text{mat}}(u, v) = \sum_{k} w_k \, \text{FMA\_Tree}_k\big(\sin 2\pi u, \cos 2\pi u, \sin 2\pi v, \cos 2\pi v, \eta_{\text{hash}}\big) \in [64, 192]\text{ B}$$
  2. **Chebyshev-KAN `.fntc-v2` Codec (`[6 -> 8 -> 13]`, `D=4`, `~2.4 KiB` FP16) + Analytical Derivatives:**
     $$\phi_{ij}(x) = \sum_{k=0}^{4} c_{ijk} T_k(x), \qquad \frac{\partial \phi_{ij}}{\partial x} = \sum_{k=1}^{4} k\, c_{ijk} U_{k-1}(x)$$
     Evaluated via `unpack2x16float` Clenshaw recurrence in `var<workgroup>` (`6` full materials simultaneously inside WebGPU's `16 KiB` limit!).
  3. **N64 Two-Cycle Irrational Combiner (`2 KiB` SRAM -> Infinite Repeat-Free Worlds):**
     $$X = \left(T_1(\mathbf{u}) - T_2(\varphi \mathbf{R}_{\text{irr}} \mathbf{u})\right) k + T_1(\sqrt{2}\,\mathbf{u})$$
  4. **Symbolic Sky/Atmosphere (`M-006`) + `1.15 KiB` `YCoCg` MatCap Micro-LUT (`M-042`).**
- **Exit Gate:** `4K` PBR material sets (stone, bark, rust metal, asphalt, foliage, fabric, masonry) compressed to **`192 B` (symbolic) or `2.4 KiB` (Chebyshev-KAN)** with **`0` external texture fetches** and **`SSIM >= 0.975`** against reference BC7 renders!

#### Lab Wave `Z-2`: Zero-Ray Closed-Form Rendering & `VU1` Workgroup Geometry
*Scope:* `M-018`, `M-019`, `M-031`–`M-034`, `M-036`–`M-041`, `M-047`, `M-049`, `M-052`–`M-056`, `M-059`–`M-066`, `M-077`, `M-094`, `M-106`  
*Target Crates:* `foreplay-render` (`lumen_zero.rs`, `megalights_substrate.rs`, `visbuf_pipeline.rs`, `water.rs`, `gpu_visbuf_3dgs_sr.rs`), `foreplay-polyamour` (`qem_impostor_baker.rs`, `polyops.rs`)

- **Exact Core Equations Implemented:**
  1. **Closed-Form Spherical Gaussian (`SG` / `ASG`) + `LTC` + `ZH3` Lighting:**
     $$\int_{S^2} G_1 G_2\, d\omega = 2\pi \boldsymbol{\mu}_m \frac{1 - e^{-2\|\boldsymbol{\lambda}_m\|}}{\|\boldsymbol{\lambda}_m\|}, \quad \boldsymbol{\lambda}_m = \lambda_1\mathbf{p}_1 + \lambda_2\mathbf{p}_2$$
  2. **Dreamcast Tile-Register Modifier Volumes + Log-Space Spherical Soft Shadows (`M-038`, `M-063`) + Pegoraro-Parker Analytic Volumetric Cones (`M-064`).**
  3. **PS2 `VU1` Workgroup Bézier/Catmull-Clark Amplification (`32 B` seeds -> Micro-Triangles) + Edgebreaker `CLERS` (`1.8 bits/tri`) + `.kkrieger` Constructive Bytecode (`M-036`, `M-047`, `M-094`).**
  4. **Workgroup `64×64` Stockham Radix-4 Ocean FFT (`16 KiB` SRAM, `0.08 ms`) + `14 B` 3DGS Splats (`M-077`, `M-106`).**
- **Exit Gate:** Glossy area-light & indirect GI parity (`SSIM >= 0.97`) with **`0` rays traced** on mid-tier hardware; mesh topology **`> 25×` smaller**; `14 B` 3DGS splats **`17.7×` smaller** than `.ply`.

#### Lab Wave `Z-3`: Pure-Math Physics, Unified Eigen-Acoustics & Koopman Surrogates
*Scope:* `M-005`, `M-007`, `M-012`, `M-016`, `M-017`, `M-024`–`M-027`, `M-035`, `M-050`, `M-058`, `M-067`–`M-076`, `M-078`–`M-088`, `M-091`  
*Target Crates:* `foreplay-physics`, `foreplay-audio`, `foreplay-core`, `foreplay-ai`, `foreplay-polyamour`

- **Exact Core Equations Implemented:**
  1. **Unified Sight-and-Sound Modal Eigen-Basis (`16` Modes Replace `50k` Tets + `20 GB` Foley):**
     $$K \boldsymbol{\phi}_k = \omega_k^2 M \boldsymbol{\phi}_k, \qquad \ddot{q}_k + 2\zeta_k \omega_k \dot{q}_k + \omega_k^2 q_k = \boldsymbol{\phi}_k^T \mathbf{f} \implies (\Delta \mathbf{V}_{\text{mesh}}, \; \text{Klank}_{\text{audio}})$$
  2. **Symplectic Yoshida-4 / Störmer-Verlet + $SO(3)$ Magnus Exponential Integrator + Exact Algebraic Cubic `TOI` (`15–30 Hz` Zero-Tunneling):**
     $$\mathbf{q}_{n+1} = \exp\!\left(\frac{\Delta t}{2}\bar{\boldsymbol{\omega}} + \frac{\Delta t^2}{24}(\boldsymbol{\omega}_n \times \boldsymbol{\omega}_{n+1})\right) \otimes \mathbf{q}_n$$
  3. **30-FLOP Polar Decomposition (`AVBD` + `IPC` Barrier Contact) + Closed-Form 2/3-Bone IK + Fourier-Hermite Crowd Gait (`448 B`) + Spectral Laplacian Flow + Eikonal `FIM` Acoustic Diffraction + `Koopman` $e^{\Lambda t}\mathbf{z}_0$ Surrogates.**
- **Exit Gate:** Energy drift `<= 1e-4` over `10,000` ticks at `20–30 Hz`; `0` bullet/vehicle tunneling at Mach 5; audio Bark-scale perceptual match `<= 1.5 dB` using `< 4 KiB` tracker + `Klank`/`PMS` procedural DSP (`0` `.wav` assets!).

#### Lab Wave `Z-4`: The "TMEM-Zero 32 KiB Challenge" & Automated `RD-Opt` Global Distiller
*Scope:* `M-020`, `M-028`, `M-096`, `M-097`, `M-101`, `M-102`, `M-112`, `M-114`, `M-116`  
*Target Crates:* `foreplay-export`, `foreplay-player`, `foreplay-verifier`, `foreplay-harness`

- **Deliverable 1 — Global Lagrange Rate-Distortion Distiller (`M-114`):** Automatically ingests any standard `.fscn` + `.glb` + 4K texture + `.wav` project and sweeps $\lambda$ to output a self-contained **TMEM-Zero Cartridge** hitting `64 KiB` WebGPU, `2 MB` thin-stream, or `2 GB` Steam Deck Impossible-Port profiles.
- **Deliverable 2 — Futamura Monolithic Shader Cooker (`M-028`)** fusing scene constants, symbolic material ASTs, and `SG` lights into zero-branch GPU kernels.
- **Deliverable 3 — Live Execution of the Flagship "TMEM-Zero 32 KiB Challenge" Benchmark Scene.**

---

### 5.3 The Flagship "TMEM-Zero 32 KiB Challenge"

**Goal:** Render and simulate a complete, lush, interactive **Coastal Temple Island** benchmark slice—featuring ocean waves with Fresnel + foam, layered mossy cliffs, swaying wind-blown pine trees, weathered carved stone ruins, a hero caped character with skeletal animation, 16 dynamic torches/lights with soft shadows, volumetric mist, physics collisions, and modal stone/wood/ocean acoustics—while **100% of the active shading, material, lighting, procedural wave, and micro-geometry working set fits simultaneously inside `<= 32,768 bytes` (`32 KiB`) of GPU `var<workgroup>` SRAM**, issuing **`0` external VRAM texture fetches during pixel shading**!

#### Exact `<= 32,768 B` (`32 KiB`) Workgroup SRAM Residency Budget

| SRAM Bank Slot | Size (`Bytes`) | Mathematical Representation & Black-Magic Contents |
| :--- | :---: | :--- |
| **Bank 0: N64-Grade Core Interference & Palette Slice** | **`4,096 B` (`4 KiB`)** | `2 × 32×32 u8` coprime basis fields (`2,048 B`, `M-029`) + `128`-entry multi-biome `u32` palette (`512 B`, `M-030`) + `32×32 u8` `YCoCg` Luma MatCap (`1,024 B`, `M-042`) + `16×16 u8×2` indirect flow-warp tile (`512 B`, `M-051`) |
| **Bank 1: Symbolic + Chebyshev-KAN Material Pack** | **`6,144 B` (`6 KiB`)** | `2` complex hero Chebyshev-KAN `[6->8->13]` materials (`2 × 2,400 B = 4,800 B`, `M-008`) + `6` distilled `PySR` symbolic material coefficient blocks (`6 × 192 B = 1,152 B`, `M-001`) + `192 B` Bruneton sky polynomial constants (`M-006`) |
| **Bank 2: Closed-Form `SG`/`ZH3` Lighting & Tile Modifier Bank** | **`4,096 B` (`4 KiB`)** | `16` Spherical Gaussian lights (`16 × 12 B = 192 B`, `M-059`) + `128` `ZH3` bounce irradiance probes (`128 × 24 B = 3,072 B`, `M-061`) + `32` tile shadow/fog modifier half-space planes (`32 × 16 B = 512 B`, `M-038`) + `TileCopperList` (`320 B`, `M-053`) |
| **Bank 3: Stockham FFT Ocean / Tile Fluid Work Area** | **`8,192 B` (`8 KiB`)** | `64×32` half-complex symmetric Hermitian Stockham ocean FFT tile (`2,048 × 4 B = 8,192 B`, exploiting conjugate symmetry $H(-\mathbf{k}) = H^*(\mathbf{k})$ to halve `16 KiB -> 8 KiB`!, `M-077`) |
| **Bank 4: `VU1` / Edgebreaker / Bone Motor Amplification Scratch** | **`8,192 B` (`8 KiB`)** | Hero `60`-bone `12 B` swing-twist pose (`720 B`, `M-050`) + `128` `VU1` Bézier grass/cloth/vine patch seeds (`128 × 32 B = 4,096 B`, `M-036`) + `Edgebreaker CLERS` meshlet ring (`3,376 B`, `M-094`) |
| **Bank 5: `16`-Mode Eigen-Physics & `Klank` Audio Register Bridge** | **`2,048 B` (`2 KiB`)** | `16`-mode soft-tree/cape Koopman/modal state (`512 B`, `M-016`/`M-075`) + `32`-voice modal acoustic resonator coefficients (`1,024 B`, `M-027`) + `512 B` `4-channel` demoscene adaptive score state (`M-058`) |
| **TOTAL WORKING SET** | **`32,768 B` (`32.00 KiB`)** | **EXACT `<= 32 KiB` SRAM CEILING — `0` external texture fetches, `0` `.wav` buffers, `0` bloated `48 B` vertex buffers!** |

*(For strict `16 KiB` WebGPU baseline adapters lacking `32 KiB` `maxComputeWorkgroupStorageSize`, **TMEM-Zero-16K Micro-Profile** folds Banks 0–5 across two disjoint passes via `TransientVramAliaser`—never exceeding `16,384 B` per dispatch!)*

---

### 5.4 Strict A/B Graduation Gate ("The Efficiency × Perceptual Law")

No wild bet graduates into Foreplay's default V3 runtime path on hype or clever math alone. Every experiment (`E`) is benchmarked strictly against its V1/industry baseline (`B`) inside `foreplay-verifier::scorecard.rs` using the **Composite Efficiency Index (`CEI`)**:

$$\text{CEI}(E) = \underbrace{\left(\frac{\text{Bytes}(B)}{\text{Bytes}(E)}\right)}_{\text{Footprint / Bandwidth Gain}} \times \underbrace{\left(\frac{\text{Nanoseconds}(B)}{\text{Nanoseconds}(E)}\right)}_{\text{Compute / Sim Speedup}}$$

#### Mandatory Pass Invariants (All Must Be Green Before Graduation)

1. **Perceptual Visual Fidelity (`foreplay-render`, `foreplay-verifier`):**
   - Multi-angle dynamic-lighting headless `wgpu` Metal/Vulkan/WebGPU render comparison must hold **`SSIM >= 0.970`** AND **`FLIP <= 0.050`** against the uncompressed ground-truth path.
   - Zero NaN/Inf pixels, zero temporal shimmer spikes across camera sweeps, zero cross-backend divergence (`|Metal - Vulkan| <= 2 LSB`).
2. **Physical Conservation & Determinism (`foreplay-physics`, `foreplay-core`):**
   - Total mechanical energy drift **$|\Delta E / E_0| \le 10^{-4}$** over `10,000` conservative ticks (`proptest` + headless rollout).
   - **`0` tunneling events** in Mach-5 continuous impact suites; **`0` interpenetration violations** in `IPC` cloth/limb stress suites.
   - Bit-identical state hashes across x86_64, Apple Silicon, and WebGPU after `1,000` lockstep ticks.
3. **Acoustic Fidelity (`foreplay-audio`):**
   - Bark-scale perceptual spectral envelope distance **`<= 1.5 dB`** vs. physical reference recording/FEA synthesis; **`0` audible zippering or phase discontinuities**.
4. **Strict Zero-Allocation & Memory Ceiling (`foreplay-verifier::zero_alloc_gate`):**
   - **`0` heap allocations** during steady-state ticks `60..600` (`CountingAllocator` enforced) and **`0` GPL contamination** inside `MPL-2.0` runtime crates.

#### Graduation Matrix & Default V3 Promotion Thresholds

| Wild-Bet Experiment Family | Legacy Baseline (`B`) | Graduating Candidate (`E`) | Target Byte Ratio | Target Time Ratio | Composite `CEI` Target | Graduation Rule (`>= 100×` Gate) |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Material Distiller (`Z-1`)** | `64 MB` BC7 / `12.28 KiB` `.fntc` | `PySR` Symbolic (`192 B`) / Chebyshev-KAN (`2.4 KiB`) | `5.2× – 333,000×` | `4× – 12×` | **`>= 20× – 4,000,000×`** | Promotes to `MathMaterialTier` V3 default if `SSIM >= 0.97` & `CEI >= 100×` vs BC7 (or `>= 20×` vs `.fntc` V1)! |
| **N64 TMEM Terrain/World (`Z-1`)** | `4K` Splat Atlases (`32 MB`) | `2 KiB` Irrational `(A-B)*C+D` Combiner | **`16,000×`** | `3× – 8×` | **`>= 48,000×`** | Replaces splat texture stacks for organic stone/soil/bark whenever `SSIM >= 0.97`. |
| **Closed-Form Lighting (`Z-2`)** | Stochastic RTGI + Cubemaps | `SG` / `ASG` + `LTC` + `ZH3` | `100× – 1,000×` | `8× – 40×` | **`>= 800× – 40,000×`** | Becomes default lighting path on WebGPU, Handheld, and Mobile (`<= 15W`) profiles + hybrid near-field desktop. |
| **Workgroup Geometry (`Z-2`)** | `48 B` Verts + `12 B` Indices | `Edgebreaker` (`1.8 b/tri`) + `VU1` Splines | `15× – 50×` | `4× – 10×` | **`>= 60× – 500×`** | Replaces uncompressed index/vertex storage across `VeloCluster` meshlets (`>= 100×` `CEI` on foliage/cables!). |
| **3DGS Compression (`Z-2`)** | `248 B/splat` Standard PLY | `14 B` Quantized Fibonacci + `YCoCg-R` | **`17.7×`** | `3× – 6×` | **`>= 53× – 106×`** | Graduates to mandatory default `.fpck-v2` 3DGS storage layout upon `SSIM >= 0.975`. |
| **Ocean FFT (`Z-2`)** | Multi-pass `512²` VRAM FFT | `64×64` Symmetric Stockham Workgroup (`8 KiB`) | **`512×`** | `6× – 12×` | **`>= 3,000×`** | Replaces multi-pass VRAM ocean FFT on mid/micro tiers immediately upon `SSIM >= 0.97`. |
| **Symplectic & Modal Physics (`Z-3`)** | `240 Hz` Substeps + `50k` Tet FEM | Yoshida-4/Magnus (`20 Hz`) + `16`-Mode Eigenbasis | `100× – 3,000×` | `10× – 100×` | **`>= 1,000× – 300,000×`** | Graduates to default destructible/soft-body/high-RPM rigid solver once $|\Delta E / E_0| \le 10^{-4}$ and `0` tunneling pass. |
| **Unified Modal Audio (`Z-3`)** | `20 GB` `.wav` Foley Banks | `200 B` `Klank` Eigen-Modes + `4 KiB` Tracker | **`100,000×+`** | `2× – 5×` | **`>= 200,000×+`** | Replaces static `.wav` impact/footstep banks in `Impossible Ports` & `<= 64 KiB` profiles when Bark error `<= 1.5 dB`. |

> **Final Axiom:** *Any wild bet passing all perceptual, energy-conservation, and zero-allocation invariants with **`CEI >= 100×`** is no longer an "experiment"—it graduates immediately into Foreplay's canonical runtime (`MPL-2.0`), permanently shrinking games from `200 GB` bloat down toward `32 KiB` of pure mathematical truth.*

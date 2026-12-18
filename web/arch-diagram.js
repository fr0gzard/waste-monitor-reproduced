/**
 * Interactive SVG Neural Network Architecture Blueprint for waste-monitor.
 *
 * Every parameter count and tensor dimension matches the actual PyTorch modules
 * in src/waste_monitor/models/emov2.py and src/waste_monitor/models/fpn_proto_seg.py
 * (6-class configuration, 5,473,546 total parameters).
 */

const TOTAL_PARAMS = 5_473_546;

const BLOCK_SPECS = {
  input: {
    name: "Input Image",
    file: "src/waste_monitor/data.py",
    params: 0,
    shape: (s) => `[B, 3, ${s}, ${s}]`,
    details:
      "Aspect-preserving letterboxed RGB frame normalized to [0, 1]. Supports any multiple of 32 (416 px bench default or 640 px matching Dio's thesis).",
  },
  stem: {
    name: "Stem (Conv 3×3 s=2 + DWConv 3×3)",
    file: "src/waste_monitor/models/emov2.py",
    params: 960,
    shape: (s) => `[B, 24, ${s / 2}, ${s / 2}]`,
    details:
      "Fast initial 2× spatial downsampling with BatchNorm + SiLU before Stage 1.",
  },
  stage1: {
    name: "EMOv2 Stage 1 — C2 (3 × I2RMB, Conv)",
    file: "src/waste_monitor/models/emov2.py",
    params: 29_472,
    shape: (s) => `[B, 48, ${s / 4}, ${s / 4}]`,
    details:
      "High-resolution local edge extractor (stride 4, 5×5 depthwise conv, expansion λ=2.0). Feeds directly into PANet P2 for crisp pixel mask boundaries.",
  },
  stage2: {
    name: "EMOv2 Stage 2 — C3 (3 × I2RMB, Conv)",
    file: "src/waste_monitor/models/emov2.py",
    params: 97_152,
    shape: (s) => `[B, 72, ${s / 8}, ${s / 8}]`,
    details:
      "Stride-8 convolutional stage (5×5 DWConv, λ=3.0) capturing small-object texture (bolts, nuts, nails) without attention overhead.",
  },
  stage3: {
    name: "EMOv2 Stage 3 — C4 (9 × I2RMB + SEW-MHSA)",
    file: "src/waste_monitor/models/emov2.py",
    params: 2_268_272,
    shape: (s) => `[B, 160, ${s / 16}, ${s / 16}]`,
    details:
      "Core global-context stage (stride 16, 9 blocks, λ=4.0, dim_head=32, 5 heads). Runs parameter-shared local + distant Spanning Expanded-Window Attention alongside 5×5 DWConv.",
  },
  stage4: {
    name: "EMOv2 Stage 4 — C5 (3 × I2RMB + SEW-MHSA)",
    file: "src/waste_monitor/models/emov2.py",
    params: 2_030_144,
    shape: (s) => `[B, 288, ${s / 32}, ${s / 32}]`,
    details:
      "Deepest semantic stage (stride 32, 3 blocks, λ=4.0, dim_head=32, 9 heads) with dynamic padding + masking so non-divisible grids (13×13 at 416 px, 20×20 at 640 px) run cleanly.",
  },
  fpn: {
    name: "PANet Top-Down FPN Path (C3k2 + GroupNorm)",
    file: "src/waste_monitor/models/fpn_proto_seg.py",
    params: 421_632,
    shape: (s) => `P2: [B, 128, ${s / 4}, ${s / 4}]`,
    details:
      "Projects (C2..C5) to 128 channels and fuses semantically strong deep maps downward (C5 → T4 → T3 → P2) using CSP-style C3k2 blocks with scale-safe GroupNorm.",
  },
  pan: {
    name: "PANet Bottom-Up Path (C3k2 + Stride-2 Down)",
    file: "src/waste_monitor/models/fpn_proto_seg.py",
    params: 358_272,
    shape: (s) => `N3/N4/N5: 128ch @ s=8,16,32`,
    details:
      "Propagates sharp spatial localization cues upward (N3 → N4 → N5) via stride-2 3×3 convolutions + C3k2 fusion for accurate boxes on overlapping waste.",
  },
  proto: {
    name: "ProtoMaskHead (32 Spatial Mask Prototypes)",
    file: "src/waste_monitor/models/fpn_proto_seg.py",
    params: 40_224,
    shape: (s) => `[B, 32, ${s / 4}, ${s / 4}]`,
    details:
      "Generates 32 shared high-resolution basis masks from P2. Per-instance masks are assembled in one matrix multiply: sigmoid(coeffs @ protos), cropped to each predicted box.",
  },
  o2m: {
    name: "One-to-Many Head (Training Supervision)",
    file: "src/waste_monitor/models/fpn_proto_seg.py",
    params: 113_709,
    shape: (s) => {
      const n = (s / 8) ** 2 + (s / 16) ** 2 + (s / 32) ** 2;
      return `[B, ${n.toLocaleString()}, 6 cls + 4 box + 32 coeff]`;
    },
    details:
      "Decoupled DFL-free anchor-free towers shared across (N3, N4, N5) with GroupNorm. Supervised with center-sampled multi-anchor Focal + GIoU + BCE/Dice loss for strong gradients.",
  },
  o2o: {
    name: "One-to-One Head (NMS-Free Inference)",
    file: "src/waste_monitor/models/fpn_proto_seg.py",
    params: 113_709,
    shape: (s) => {
      const n = (s / 8) ** 2 + (s / 16) ** 2 + (s / 32) ** 2;
      return `[B, ${n.toLocaleString()}, 6 cls + 4 box + 32 coeff]`;
    },
    details:
      "YOLO26-style parallel branch trained with strict 1-to-1 cost-minimizing matching (each GT object assigned to at most one unique grid cell), enabling direct NMS-free inference.",
  },
  post: {
    name: "Mask Assembly → BoT-SORT → EventFuser",
    file: "src/waste_monitor/tracking.py + events.py",
    params: 0,
    shape: () => "list[WasteEvent] (deduplicated)",
    details:
      "Assembles instance masks, tracks objects across frames with an 8-state Kalman filter + rolling-window Temporal Smoothing, then confirms each track_id at most once against a nearby load-cell weight spike and ultrasonic fill level.",
  },
};

function fmtParams(n) {
  if (n === 0) return "0 (non-parametric)";
  const pct = ((n / TOTAL_PARAMS) * 100).toFixed(1);
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M (${pct}%)`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}K (${pct}%)`;
  return `${n} (${pct}%)`;
}

function buildMainSvg(size, selectedId) {
  const s2 = size / 2;
  const s4 = size / 4;
  const s8 = size / 8;
  const s16 = size / 16;
  const s32 = size / 32;
  const anchors = (s8 * s8 + s16 * s16 + s32 * s32).toLocaleString();

  const sel = (id) => (id === selectedId ? "arch-node is-selected" : "arch-node");

  return `
  <svg viewBox="0 0 1080 510" class="arch-svg" role="img" aria-label="EMOv2-5M PANet dual-head neural network architecture diagram">
    <defs>
      <marker id="arr-cyan" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8" />
      </marker>
      <marker id="arr-emerald" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#34d399" />
      </marker>
      <marker id="arr-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#f59e0b" />
      </marker>
      <marker id="arr-muted" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b" />
      </marker>
    </defs>

    <!-- Column headers -->
    <text x="115" y="24" class="arch-col-hdr">1. EMOv2-5M BACKBONE (4.43M)</text>
    <text x="365" y="24" class="arch-col-hdr">2. TOP-DOWN FPN</text>
    <text x="565" y="24" class="arch-col-hdr">3. BOTTOM-UP PAN</text>
    <text x="775" y="24" class="arch-col-hdr">4. DUAL SEG HEADS</text>
    <text x="975" y="24" class="arch-col-hdr">5. TRACK + FUSE</text>

    <!-- Subtle column lane backgrounds -->
    <rect x="16" y="34" width="204" height="460" rx="12" class="arch-lane" />
    <rect x="242" y="34" width="204" height="460" rx="12" class="arch-lane" />
    <rect x="468" y="34" width="194" height="460" rx="12" class="arch-lane" />
    <rect x="684" y="34" width="196" height="460" rx="12" class="arch-lane" />
    <rect x="900" y="34" width="164" height="460" rx="12" class="arch-lane" />

    <!-- === COLUMN 1: INPUT + STEM + EMOv2 STAGES === -->
    <g class="${sel("input")}" data-block="input" tabindex="0">
      <rect x="30" y="48" width="176" height="48" rx="8" class="node-box node-neutral" />
      <text x="118" y="68" class="node-title">Input RGB Image</text>
      <text x="118" y="85" class="node-sub">3 × ${size} × ${size}</text>
    </g>

    <g class="${sel("stem")}" data-block="stem" tabindex="0">
      <rect x="30" y="114" width="176" height="50" rx="8" class="node-box node-conv" />
      <text x="118" y="135" class="node-title">Stem (3×3 s=2 + DW)</text>
      <text x="118" y="152" class="node-sub">24 × ${s2} × ${s2} · 960p</text>
    </g>

    <g class="${sel("stage1")}" data-block="stage1" tabindex="0">
      <rect x="30" y="184" width="176" height="58" rx="8" class="node-box node-conv" />
      <text x="118" y="205" class="node-title">Stage 1 · C2 (3× I2RMB)</text>
      <text x="118" y="222" class="node-sub">48 × ${s4} × ${s4} · s=4</text>
      <text x="118" y="236" class="node-meta">Conv 5×5 DW · 29.5K</text>
    </g>

    <g class="${sel("stage2")}" data-block="stage2" tabindex="0">
      <rect x="30" y="262" width="176" height="58" rx="8" class="node-box node-conv" />
      <text x="118" y="283" class="node-title">Stage 2 · C3 (3× I2RMB)</text>
      <text x="118" y="300" class="node-sub">72 × ${s8} × ${s8} · s=8</text>
      <text x="118" y="314" class="node-meta">Conv 5×5 DW · 97.2K</text>
    </g>

    <g class="${sel("stage3")}" data-block="stage3" tabindex="0">
      <rect x="30" y="340" width="176" height="62" rx="8" class="node-box node-attn" />
      <text x="118" y="361" class="node-title">Stage 3 · C4 (9× I2RMB)</text>
      <text x="118" y="378" class="node-sub">160 × ${s16} × ${s16} · s=16</text>
      <text x="118" y="394" class="node-meta">SEW-MHSA + 5×5 DW · 2.27M</text>
    </g>

    <g class="${sel("stage4")}" data-block="stage4" tabindex="0">
      <rect x="30" y="420" width="176" height="62" rx="8" class="node-box node-attn" />
      <text x="118" y="441" class="node-title">Stage 4 · C5 (3× I2RMB)</text>
      <text x="118" y="458" class="node-sub">288 × ${s32} × ${s32} · s=32</text>
      <text x="118" y="474" class="node-meta">SEW-MHSA + 5×5 DW · 2.03M</text>
    </g>

    <!-- Vertical backbone arrows -->
    <line x1="118" y1="96" x2="118" y2="112" class="edge edge-cyan" marker-end="url(#arr-cyan)" />
    <line x1="118" y1="164" x2="118" y2="182" class="edge edge-cyan" marker-end="url(#arr-cyan)" />
    <line x1="118" y1="242" x2="118" y2="260" class="edge edge-cyan" marker-end="url(#arr-cyan)" />
    <line x1="118" y1="320" x2="118" y2="338" class="edge edge-cyan" marker-end="url(#arr-cyan)" />
    <line x1="118" y1="402" x2="118" y2="418" class="edge edge-cyan" marker-end="url(#arr-cyan)" />

    <!-- === COLUMN 2: TOP-DOWN FPN (C3k2) === -->
    <g class="${sel("fpn")}" data-block="fpn" tabindex="0">
      <rect x="260" y="184" width="168" height="58" rx="8" class="node-box node-neck" />
      <text x="344" y="206" class="node-title">P2 · C3k2 (128ch)</text>
      <text x="344" y="223" class="node-sub">128 × ${s4} × ${s4} · s=4</text>
      <text x="344" y="236" class="node-meta">High-res mask features</text>

      <rect x="260" y="262" width="168" height="58" rx="8" class="node-box node-neck" />
      <text x="344" y="284" class="node-title">T3 · C3k2 (128ch)</text>
      <text x="344" y="301" class="node-sub">128 × ${s8} × ${s8} · s=8</text>
      <text x="344" y="314" class="node-meta">Cat(L3, Up(T4))</text>

      <rect x="260" y="340" width="168" height="62" rx="8" class="node-box node-neck" />
      <text x="344" y="362" class="node-title">T4 · C3k2 (128ch)</text>
      <text x="344" y="379" class="node-sub">128 × ${s16} × ${s16} · s=16</text>
      <text x="344" y="394" class="node-meta">Cat(L4, Up(L5))</text>

      <rect x="260" y="420" width="168" height="62" rx="8" class="node-box node-neck" />
      <text x="344" y="442" class="node-title">L5 · 1×1 Lateral</text>
      <text x="344" y="459" class="node-sub">128 × ${s32} × ${s32} · s=32</text>
      <text x="344" y="474" class="node-meta">GroupNorm + SiLU</text>
    </g>

    <!-- Lateral arrows C2..C5 -> FPN -->
    <line x1="206" y1="213" x2="258" y2="213" class="edge edge-cyan" marker-end="url(#arr-cyan)" />
    <line x1="206" y1="291" x2="258" y2="291" class="edge edge-cyan" marker-end="url(#arr-cyan)" />
    <line x1="206" y1="371" x2="258" y2="371" class="edge edge-cyan" marker-end="url(#arr-cyan)" />
    <line x1="206" y1="451" x2="258" y2="451" class="edge edge-cyan" marker-end="url(#arr-cyan)" />

    <!-- Top-down upsample arrows (L5 -> T4 -> T3 -> P2) -->
    <line x1="344" y1="420" x2="344" y2="404" class="edge edge-amber edge-dashed" marker-end="url(#arr-amber)" />
    <line x1="344" y1="340" x2="344" y2="322" class="edge edge-amber edge-dashed" marker-end="url(#arr-amber)" />
    <line x1="344" y1="262" x2="344" y2="244" class="edge edge-amber edge-dashed" marker-end="url(#arr-amber)" />

    <!-- === COLUMN 3: BOTTOM-UP PAN (C3k2) === -->
    <g class="${sel("pan")}" data-block="pan" tabindex="0">
      <rect x="484" y="262" width="162" height="58" rx="8" class="node-box node-pan" />
      <text x="565" y="284" class="node-title">N3 · Small Objects</text>
      <text x="565" y="301" class="node-sub">128 × ${s8} × ${s8} · s=8</text>
      <text x="565" y="314" class="node-meta">Direct from T3</text>

      <rect x="484" y="340" width="162" height="62" rx="8" class="node-box node-pan" />
      <text x="565" y="362" class="node-title">N4 · C3k2 Fusion</text>
      <text x="565" y="379" class="node-sub">128 × ${s16} × ${s16} · s=16</text>
      <text x="565" y="394" class="node-meta">Cat(T4, Down(N3))</text>

      <rect x="484" y="420" width="162" height="62" rx="8" class="node-box node-pan" />
      <text x="565" y="442" class="node-title">N5 · C3k2 Fusion</text>
      <text x="565" y="459" class="node-sub">128 × ${s32} × ${s32} · s=32</text>
      <text x="565" y="474" class="node-meta">Cat(L5, Down(N4))</text>
    </g>

    <!-- FPN -> PAN horizontal connections -->
    <line x1="428" y1="291" x2="482" y2="291" class="edge edge-emerald" marker-end="url(#arr-emerald)" />
    <line x1="428" y1="371" x2="482" y2="371" class="edge edge-emerald" marker-end="url(#arr-emerald)" />
    <line x1="428" y1="451" x2="482" y2="451" class="edge edge-emerald" marker-end="url(#arr-emerald)" />

    <!-- Bottom-up stride-2 downsample arrows (N3 -> N4 -> N5) -->
    <line x1="565" y1="320" x2="565" y2="338" class="edge edge-emerald" marker-end="url(#arr-emerald)" />
    <line x1="565" y1="402" x2="565" y2="418" class="edge edge-emerald" marker-end="url(#arr-emerald)" />

    <!-- === COLUMN 4: PROTO HEAD + DUAL O2O / O2M HEADS === -->
    <g class="${sel("proto")}" data-block="proto" tabindex="0">
      <rect x="698" y="176" width="168" height="74" rx="8" class="node-box node-proto" />
      <text x="782" y="198" class="node-title">ProtoMaskHead</text>
      <text x="782" y="216" class="node-sub">32 × ${s4} × ${s4} protos</text>
      <text x="782" y="232" class="node-meta">2× DW-Sep + 1×1 · 40.2K</text>
    </g>

    <g class="${sel("o2o")}" data-block="o2o" tabindex="0">
      <rect x="698" y="280" width="168" height="86" rx="8" class="node-box node-o2o" />
      <text x="782" y="302" class="node-title">One-to-One Head ★</text>
      <text x="782" y="320" class="node-sub">NMS-Free Inference</text>
      <text x="782" y="336" class="node-sub">${anchors} grid pts</text>
      <text x="782" y="352" class="node-meta">cls + LTRB + 32 coeffs · 114K</text>
    </g>

    <g class="${sel("o2m")}" data-block="o2m" tabindex="0">
      <rect x="698" y="390" width="168" height="86" rx="8" class="node-box node-o2m" />
      <text x="782" y="412" class="node-title">One-to-Many Head</text>
      <text x="782" y="430" class="node-sub">Train Supervision</text>
      <text x="782" y="446" class="node-sub">${anchors} grid pts</text>
      <text x="782" y="462" class="node-meta">Multi-anchor loss · 114K</text>
    </g>

    <!-- P2 -> ProtoMaskHead long arc across lane 3 -->
    <path d="M 428 213 L 696 213" class="edge edge-amber" marker-end="url(#arr-amber)" />

    <!-- PAN N3/N4/N5 bus -> Dual heads -->
    <path d="M 646 291 L 670 291 L 670 451 L 646 451" class="edge edge-emerald" fill="none" />
    <line x1="646" y1="371" x2="670" y2="371" class="edge edge-emerald" />
    <line x1="670" y1="323" x2="696" y2="323" class="edge edge-emerald" marker-end="url(#arr-emerald)" />
    <line x1="670" y1="433" x2="696" y2="433" class="edge edge-muted edge-dashed" marker-end="url(#arr-muted)" />

    <!-- === COLUMN 5: MASK ASSEMBLY -> BoT-SORT -> EventFuser === -->
    <g class="${sel("post")}" data-block="post" tabindex="0">
      <rect x="912" y="186" width="140" height="68" rx="8" class="node-box node-proto" />
      <text x="982" y="209" class="node-title">Mask Assembly</text>
      <text x="982" y="226" class="node-sub">σ(coeffs @ protos)</text>
      <text x="982" y="242" class="node-meta">Box-crop + upsample</text>

      <rect x="912" y="284" width="140" height="72" rx="8" class="node-box node-pan" />
      <text x="982" y="307" class="node-title">BoT-SORT Tracker</text>
      <text x="982" y="324" class="node-sub">8-state Kalman</text>
      <text x="982" y="340" class="node-meta">+ Temporal Smoothing</text>

      <rect x="912" y="388" width="140" height="84" rx="8" class="node-box node-o2o" />
      <text x="982" y="411" class="node-title">EventFuser</text>
      <text x="982" y="428" class="node-sub">+ Load Cell Δg</text>
      <text x="982" y="444" class="node-sub">+ Ultrasonic %</text>
      <text x="982" y="460" class="node-meta">→ Confirmed Log</text>
    </g>

    <!-- Heads -> Mask Assembly -> BoT-SORT -> EventFuser -->
    <line x1="866" y1="213" x2="910" y2="213" class="edge edge-amber" marker-end="url(#arr-amber)" />
    <path d="M 866 323 L 888 323 L 888 232 L 910 232" class="edge edge-cyan" fill="none" marker-end="url(#arr-cyan)" />
    <line x1="982" y1="254" x2="982" y2="282" class="edge edge-cyan" marker-end="url(#arr-cyan)" />
    <line x1="982" y1="356" x2="982" y2="386" class="edge edge-emerald" marker-end="url(#arr-emerald)" />
  </svg>`;
}

function buildI2RMBZoomSvg() {
  return `
  <svg viewBox="0 0 980 185" class="arch-svg" role="img" aria-label="Internal I2RMB and SEW-MHSA block structure">
    <defs>
      <marker id="arr-z" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8" />
      </marker>
    </defs>

    <!-- Single-residual outer skip arc -->
    <path d="M 55 96 L 55 24 L 912 24 L 912 80" class="edge edge-cyan edge-dashed" fill="none" marker-end="url(#arr-z)" />
    <text x="485" y="17" class="node-meta">One-Residual Meta Mobile Block Shortcut (stride=1, C_in = C_out)</text>

    <!-- Input X -->
    <rect x="14" y="74" width="80" height="44" rx="8" class="node-box node-neutral" />
    <text x="54" y="93" class="node-title">X</text>
    <text x="54" y="109" class="node-sub">C × H × W</text>

    <!-- LayerNorm2d -->
    <rect x="116" y="74" width="102" height="44" rx="8" class="node-box node-conv" />
    <text x="167" y="93" class="node-title">LayerNorm2d</text>
    <text x="167" y="109" class="node-sub">channel-first</text>

    <!-- SEW-MHSA Box -->
    <rect x="242" y="44" width="276" height="122" rx="10" class="node-box node-attn" />
    <text x="380" y="64" class="node-title">SEW-MHSA (Stages 3 &amp; 4)</text>
    <text x="380" y="82" class="node-sub">Q, K: unexpanded (C) · V: expanded (λC)</text>
    <rect x="256" y="94" width="118" height="34" rx="6" class="node-box node-neutral" />
    <text x="315" y="109" class="node-meta">Neighbor Windows</text>
    <text x="315" y="122" class="node-meta">(w × w local)</text>
    <rect x="386" y="94" width="118" height="34" rx="6" class="node-box node-neutral" />
    <text x="445" y="109" class="node-meta">Distant Windows</text>
    <text x="445" y="122" class="node-meta">(strided global)</text>
    <text x="380" y="152" class="node-meta">Parameter-shared dual attention → 0.5 × (local + distant)</text>

    <!-- DWConv 5x5 + local skip -->
    <rect x="546" y="66" width="136" height="60" rx="8" class="node-box node-neck" />
    <text x="614" y="88" class="node-title">5×5 DWConv</text>
    <text x="614" y="104" class="node-sub">λC · BN + SiLU</text>
    <text x="614" y="118" class="node-meta">+ inner skip (h + DW(h))</text>

    <!-- 1x1 Proj + LayerScale -->
    <rect x="708" y="66" width="152" height="60" rx="8" class="node-box node-o2o" />
    <text x="784" y="88" class="node-title">1×1 Proj + γ Scale</text>
    <text x="784" y="104" class="node-sub">λC → C_out · BN</text>
    <text x="784" y="118" class="node-meta">LayerScale (1e-6) + DropPath</text>

    <!-- Residual Add Circle -->
    <circle cx="912" cy="96" r="16" class="node-box node-o2o" />
    <text x="912" y="101" class="node-title">+</text>

    <!-- Arrows -->
    <line x1="94" y1="96" x2="114" y2="96" class="edge edge-cyan" marker-end="url(#arr-z)" />
    <line x1="218" y1="96" x2="240" y2="96" class="edge edge-cyan" marker-end="url(#arr-z)" />
    <line x1="518" y1="96" x2="544" y2="96" class="edge edge-cyan" marker-end="url(#arr-z)" />
    <line x1="682" y1="96" x2="706" y2="96" class="edge edge-cyan" marker-end="url(#arr-z)" />
    <line x1="860" y1="96" x2="894" y2="96" class="edge edge-cyan" marker-end="url(#arr-z)" />
  </svg>`;
}

export function initArchitectureDiagram() {
  const host = document.getElementById("arch-svg-host");
  const zoomHost = document.getElementById("i2rmb-svg-host");
  const inspector = document.getElementById("arch-inspector");
  const btn416 = document.getElementById("btn-res-416");
  const btn640 = document.getElementById("btn-res-640");
  if (!host || !inspector) return;

  let currentSize = 416;
  let selectedBlock = "stage3";

  function renderInspector(blockId) {
    const spec = BLOCK_SPECS[blockId] || BLOCK_SPECS.stage3;
    inspector.innerHTML = `
      <div class="inspector-top">
        <div>
          <span class="card-kicker">Selected Module</span>
          <h4>${spec.name}</h4>
        </div>
        <div class="inspector-badges">
          <span class="badge badge-accent">${spec.shape(currentSize)}</span>
          <span class="badge badge-ok">${fmtParams(spec.params)}</span>
        </div>
      </div>
      <p class="muted small">${spec.details}</p>
      <div class="mono small muted">Source: <code>${spec.file}</code></div>
    `;
  }

  function renderDiagram() {
    host.innerHTML = buildMainSvg(currentSize, selectedBlock);
    renderInspector(selectedBlock);

    host.querySelectorAll("[data-block]").forEach((el) => {
      const pick = () => {
        selectedBlock = el.getAttribute("data-block");
        renderDiagram();
      };
      el.addEventListener("click", pick);
      el.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          pick();
        }
      });
    });
  }

  if (zoomHost) {
    zoomHost.innerHTML = buildI2RMBZoomSvg();
  }

  const setSize = (sz) => {
    currentSize = sz;
    btn416.classList.toggle("btn-primary", sz === 416);
    btn416.classList.toggle("btn-ghost", sz !== 416);
    btn640.classList.toggle("btn-primary", sz === 640);
    btn640.classList.toggle("btn-ghost", sz !== 640);
    renderDiagram();
  };

  btn416?.addEventListener("click", () => setSize(416));
  btn640?.addEventListener("click", () => setSize(640));

  renderDiagram();
}

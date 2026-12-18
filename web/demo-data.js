/**
 * Deterministic simulated offline replay data matching WasteMonitorPipeline's schema.
 *
 * All sensor readings here are explicitly labelled source: "simulated".
 * Replace this module with exported JSON from a real offline video run once
 * EMOv2-5M weights are trained on your dataset.
 */

export const DEMO_SESSION = {
  duration_s: 12.0,
  baseline_fill_pct: 18,
  sensor_source: "simulated",
  min_weight_delta_g: 5.0,
  max_time_gap_s: 2.0,
  class_colors: {
    kaleng: "#38bdf8",
    kaca: "#34d399",
    baut: "#f59e0b",
    mur: "#a78bfa",
    paku: "#fb7185",
    daun: "#4ade80",
  },
  // Each item travels across the bin chute [start_s, end_s] with a clean
  // BoT-SORT track_id and polygon shape for the canvas overlay.
  tracks: [
    {
      track_id: 1,
      label: "kaleng",
      confidence: 0.91,
      start_s: 0.8,
      end_s: 3.1,
      startPos: [145, 55],
      endPos: [200, 265],
      size: [62, 108],
      angle: -0.18,
      shape: "can",
    },
    {
      // False camera sighting (passes above chute, 0g load-cell spike -> rejected)
      track_id: 2,
      label: "daun",
      confidence: 0.64,
      start_s: 3.4,
      end_s: 5.0,
      startPos: [420, 95],
      endPos: [460, 145],
      size: [54, 42],
      angle: 0.35,
      shape: "leaf",
    },
    {
      // Overlapping pair (tumpang tindih): kaca + baut entering close together
      track_id: 3,
      label: "kaca",
      confidence: 0.88,
      start_s: 5.5,
      end_s: 8.2,
      startPos: [240, 50],
      endPos: [275, 255],
      size: [66, 128],
      angle: -0.45,
      shape: "bottle",
    },
    {
      track_id: 4,
      label: "baut",
      confidence: 0.86,
      start_s: 6.1,
      end_s: 8.6,
      startPos: [305, 55],
      endPos: [295, 240],
      size: [58, 72],
      angle: 0.55,
      shape: "bolt",
    },
    {
      track_id: 5,
      label: "paku",
      confidence: 0.83,
      start_s: 9.0,
      end_s: 11.4,
      startPos: [370, 52],
      endPos: [345, 265],
      size: [36, 94],
      angle: 0.25,
      shape: "nail",
    },
  ],
  // Simulated load-cell + ultrasonic events (timestamped spikes)
  sensor_readings: [
    {
      timestamp_s: 2.35,
      weight_delta_g: 18.4,
      fill_level_pct: 29,
      source: "simulated",
    },
    {
      // Noise bump during track #2 (< 5g threshold -> EventFuser rejects!)
      timestamp_s: 4.2,
      weight_delta_g: 1.2,
      fill_level_pct: 29,
      source: "simulated",
    },
    {
      timestamp_s: 7.2,
      weight_delta_g: 142.0,
      fill_level_pct: 47,
      source: "simulated",
    },
    {
      timestamp_s: 7.95,
      weight_delta_g: 24.5,
      fill_level_pct: 51,
      source: "simulated",
    },
    {
      timestamp_s: 10.65,
      weight_delta_g: 11.8,
      fill_level_pct: 56,
      source: "simulated",
    },
  ],
};

/**
 * Interactive EventFuser Playground scenarios demonstrating every boundary rule.
 */
export const FUSER_SCENARIOS = [
  {
    title: "Valid drop — bottle enters & load cell spikes",
    tracked: { track_id: 10, label: "kaca", confidence: 0.92, timestamp_s: 10.0 },
    reading: { timestamp_s: 10.8, weight_delta_g: 42.0, fill_level_pct: 34, source: "simulated" },
  },
  {
    title: "Same bottle seen on next video frame (same track_id)",
    tracked: { track_id: 10, label: "kaca", confidence: 0.94, timestamp_s: 10.9 },
    reading: { timestamp_s: 11.0, weight_delta_g: 42.0, fill_level_pct: 34, source: "simulated" },
  },
  {
    title: "False camera trigger — shadow/hand waves with tiny load-cell noise",
    tracked: { track_id: 11, label: "daun", confidence: 0.61, timestamp_s: 15.0 },
    reading: { timestamp_s: 15.3, weight_delta_g: 1.8, fill_level_pct: 34, source: "simulated" },
  },
  {
    title: "Late sensor spike — weight arrives too long after track disappeared",
    tracked: { track_id: 12, label: "kaleng", confidence: 0.88, timestamp_s: 20.0 },
    reading: { timestamp_s: 23.6, weight_delta_g: 19.5, fill_level_pct: 41, source: "simulated" },
  },
  {
    title: "Small metal fastener (baut) — tests min_weight_delta_g sensitivity",
    tracked: { track_id: 13, label: "baut", confidence: 0.85, timestamp_s: 28.0 },
    reading: { timestamp_s: 28.5, weight_delta_g: 9.0, fill_level_pct: 42, source: "simulated" },
  },
];

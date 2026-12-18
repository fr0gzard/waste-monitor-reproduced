/**
 * Browser mirror of src/waste_monitor/events.py (EventFuser).
 *
 * One tracked object plus one nearby positive weight change becomes at most
 * one confirmed WasteEvent, preserving explicit sensor provenance
 * ("recorded" or "simulated").
 */

export class EventFuser {
  constructor({ minWeightDeltaG, maxTimeGapS }) {
    if (minWeightDeltaG <= 0) {
      throw new Error("min_weight_delta_g must be positive");
    }
    if (maxTimeGapS < 0) {
      throw new Error("max_time_gap_s must not be negative");
    }
    this.minWeightDeltaG = minWeightDeltaG;
    this.maxTimeGapS = maxTimeGapS;
    this._confirmedTrackIds = new Set();
  }

  reset() {
    this._confirmedTrackIds.clear();
  }

  /**
   * Evaluate a (tracked, reading) pair and return { event, reason }.
   */
  evaluate(tracked, reading) {
    if (reading.source !== "recorded" && reading.source !== "simulated") {
      throw new Error("source must be 'recorded' or 'simulated'");
    }
    if (reading.fill_level_pct < 0 || reading.fill_level_pct > 100) {
      throw new Error("fill_level_pct must be between 0 and 100");
    }
    if (this._confirmedTrackIds.has(tracked.track_id)) {
      return {
        event: null,
        reason: `Duplicate track_id #${tracked.track_id} already confirmed`,
      };
    }
    if (reading.weight_delta_g < this.minWeightDeltaG) {
      return {
        event: null,
        reason: `Weight Δ (+${reading.weight_delta_g.toFixed(1)}g) < min ${this.minWeightDeltaG.toFixed(1)}g`,
      };
    }
    const gap = Math.abs(reading.timestamp_s - tracked.timestamp_s);
    if (gap > this.maxTimeGapS) {
      return {
        event: null,
        reason: `Time gap (${gap.toFixed(2)}s) > max ${this.maxTimeGapS.toFixed(2)}s`,
      };
    }

    this._confirmedTrackIds.add(tracked.track_id);
    return {
      event: {
        track_id: tracked.track_id,
        label: tracked.label,
        confidence: tracked.confidence,
        timestamp_s: reading.timestamp_s,
        weight_delta_g: reading.weight_delta_g,
        fill_level_pct: reading.fill_level_pct,
        sensor_source: reading.source,
      },
      reason: "Confirmed",
    };
  }
}

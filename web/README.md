# Portfolio Website & Interactive Sensor-Fusion Dashboard (`web/`)

Zero-build static portfolio site for `waste-monitor` — combines the original ITS
smart-bin thesis story (sensor integration + real-time monitoring) with an
interactive synchronized demo of the EMOv2-5M + BoT-SORT + `EventFuser` pipeline.

## Run locally

```bash
python -m http.server -d web 8080
```

Then open `http://localhost:8080` in your browser.

## Customizing with your real assets

1. **Thesis photos & diagrams:** Place your physical bin photo at
   `web/assets/thesis-bin.jpg` and sensor architecture diagram at
   `web/assets/sensor-arch.png`, then swap the `.media-slot` placeholders in
   `web/index.html`.
2. **Real offline video & events:** Replace `web/demo-data.js` with JSON
   exported from `WasteMonitorPipeline.run_sequence(...)` (keeping
   `sensor_source` set to `"recorded"` or `"simulated"`).
3. **In-browser EMOv2-5M inference (ready now):** Click **Load `.onnx` Model** in the
   ONNX Runtime Web Lab (`web/onnx-lab.js`) to load your exported `zerowaste_emov2_5m.onnx`
   directly from disk, or copy it to `web/models/zerowaste_emov2_5m.onnx` for automatic
   loading when the page opens.

## Free static deployment

No build step required — deploy the `web/` directory directly to **GitHub Pages**,
**Vercel**, or **Cloudflare Pages**.

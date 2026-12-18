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
3. **In-browser EMOv2-5M inference:** Export trained `best.pt` to
   `web/models/emov2_5m.onnx` and wire `onnxruntime-web` into the `#onnx-dropzone`
   handler in `web/app.js`.

## Free static deployment

No build step required — deploy the `web/` directory directly to **GitHub Pages**,
**Vercel**, or **Cloudflare Pages**.

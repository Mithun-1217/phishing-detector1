"""
Live Web UI Demo for Hybrid ML-Based Phishing Website Detection.

Usage:
    python src/demo_app.py [--port 8501]
Then open http://127.0.0.1:8501 in your browser.
"""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
import traceback
from urllib.parse import urlparse

from predict import predict_url

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIVE_DEMO_DIR = os.path.join(PROJECT_ROOT, "results", "live_demo")

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Phishing Website Detector — Live Demo</title>
  <style>
    :root {
      --bg: #0f172a; --card: #1e293b; --muted: #94a3b8; --text: #f8fafc;
      --border: #334155; --accent: #38bdf8; --green: #22c55e; --red: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg); color: var(--text); padding: 32px 16px;
    }
    .container { max-width: 960px; margin: 0 auto; }
    h1 { margin: 0 0 6px; font-size: 1.75rem; }
    .subtitle { color: var(--muted); margin: 0 0 24px; font-size: 0.95rem; }
    .card {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 12px; padding: 20px; margin-bottom: 20px;
    }
    .input-row { display: flex; gap: 10px; flex-wrap: wrap; }
    input[type="text"] {
      flex: 1; min-width: 260px; padding: 12px 14px; border-radius: 8px;
      border: 1px solid var(--border); background: #0b1220; color: var(--text); font-size: 1rem;
    }
    button {
      padding: 12px 20px; border-radius: 8px; border: none; font-weight: 600;
      cursor: pointer; background: var(--accent); color: #0f172a; font-size: 0.95rem;
    }
    button:disabled { opacity: 0.6; cursor: wait; }
    .presets { margin-top: 12px; display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
    .preset-btn {
      background: #0b1220; color: var(--muted); border: 1px solid var(--border);
      padding: 5px 10px; font-size: 0.82rem; font-weight: 500;
    }
    .preset-btn:hover { color: var(--text); border-color: var(--accent); }
    .verdict {
      display: inline-block; padding: 6px 14px; border-radius: 999px;
      font-weight: 700; font-size: 0.95rem; letter-spacing: 0.03em;
    }
    .verdict.legit { background: rgba(34, 197, 94, 0.18); color: #4ade80; border: 1px solid var(--green); }
    .verdict.phish { background: rgba(239, 68, 68, 0.18); color: #f87171; border: 1px solid var(--red); }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 16px; }
    @media (max-width: 720px) { .grid { grid-template-columns: 1fr; } }
    .preview-box {
      background: #0b1220; border: 1px solid var(--border); border-radius: 8px;
      padding: 12px; text-align: center;
    }
    .preview-box img { max-width: 100%; max-height: 260px; border-radius: 6px; }
    .label { color: var(--muted); font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 6px; }
    ul { margin: 8px 0 0 18px; padding: 0; }
    li { margin-bottom: 5px; line-height: 1.4; }
    table { width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 0.88rem; }
    th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); }
    .hidden { display: none; }
    .error { color: #f87171; margin-top: 10px; }
  </style>
</head>
<body>
  <div class="container">
    <h1>Hybrid ML Phishing Website Detector</h1>
    <p class="subtitle">Joint Visual Logo + OCR + Textual/Domain Identity Classification (adapted from Tan et al., 2023)</p>

    <div class="card">
      <div class="input-row">
        <input id="urlInput" type="text" placeholder="Enter URL to inspect (e.g., https://github.com)" value="https://github.com" />
        <button id="scanBtn" onclick="analyzeUrl()">Analyze Website</button>
      </div>
      <div class="presets">
        <span style="color: var(--muted); font-size: 0.82rem;">Try:</span>
        <button class="preset-btn" onclick="setUrl('https://github.com')">github.com</button>
        <button class="preset-btn" onclick="setUrl('https://google.com')">google.com</button>
        <button class="preset-btn" onclick="setUrl('https://wikipedia.org')">wikipedia.org</button>
      </div>
      <div id="statusMsg" style="margin-top:10px; color:var(--muted); font-size:0.9rem;"></div>
      <div id="errorMsg" class="error hidden"></div>
    </div>

    <div id="resultCard" class="card hidden">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
        <div>
          <div class="label">Classification Verdict</div>
          <span id="verdictBadge" class="verdict"></span>
          <span id="confidenceText" style="margin-left:10px; font-size:1.05rem; font-weight:600;"></span>
        </div>
        <div style="text-align:right;">
          <div class="label">Domain / Registrable Stem</div>
          <div id="domainInfo" style="font-weight:600;"></div>
        </div>
      </div>

      <div class="grid">
        <div class="preview-box">
          <div class="label">Rendered Page Screenshot</div>
          <img id="screenImg" src="" alt="Screenshot" />
        </div>
        <div class="preview-box">
          <div class="label">Top Extracted Logo Candidate</div>
          <img id="logoImg" src="" alt="No logo extracted" />
          <div id="noLogoText" style="color:var(--muted); padding:24px 0;" class="hidden">No pre-filtered logo candidate</div>
          <div style="margin-top:12px; text-align:left; font-size:0.9rem;">
            <div><strong>Keywords:</strong> <span id="kwText"></span></div>
            <div style="margin-top:4px;"><strong>Logo OCR:</strong> <span id="ocrText"></span></div>
          </div>
        </div>
      </div>

      <div style="margin-top:18px;">
        <div class="label">Decision Signals</div>
        <ul id="signalsList"></ul>
      </div>

      <details style="margin-top:16px;">
        <summary style="cursor:pointer; color:var(--accent); font-weight:600;">Inspect Extracted Feature Vector</summary>
        <table>
          <thead><tr><th>Feature</th><th>Value</th></tr></thead>
          <tbody id="featuresBody"></tbody>
        </table>
      </details>
    </div>
  </div>

  <script>
    function setUrl(u) { document.getElementById('urlInput').value = u; }
    async function analyzeUrl() {
      const url = document.getElementById('urlInput').value.trim();
      if (!url) return;
      const btn = document.getElementById('scanBtn');
      const status = document.getElementById('statusMsg');
      const err = document.getElementById('errorMsg');
      const card = document.getElementById('resultCard');
      btn.disabled = true;
      err.classList.add('hidden');
      status.textContent = 'Rendering page in headless Chrome, extracting logo, OCR & textual features...';
      try {
        const res = await fetch('/api/predict', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ url })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Prediction failed');

        const badge = document.getElementById('verdictBadge');
        badge.textContent = data.prediction.toUpperCase();
        badge.className = 'verdict ' + (data.label === 1 ? 'phish' : 'legit');
        document.getElementById('confidenceText').textContent =
          `${data.confidence}% confidence (Phish: ${data.phishing_probability}% | Legit: ${data.legitimate_probability}%)`;
        document.getElementById('domainInfo').textContent = `${data.domain} (${data.registrable_stem})`;

        const screenImg = document.getElementById('screenImg');
        if (data.screenshot_url) { screenImg.src = data.screenshot_url; screenImg.classList.remove('hidden'); }
        else { screenImg.classList.add('hidden'); }

        const logoImg = document.getElementById('logoImg');
        const noLogo = document.getElementById('noLogoText');
        if (data.logo_url) { logoImg.src = data.logo_url; logoImg.classList.remove('hidden'); noLogo.classList.add('hidden'); }
        else { logoImg.classList.add('hidden'); noLogo.classList.remove('hidden'); }

        document.getElementById('kwText').textContent = (data.keywords || []).join(', ') || '(none)';
        document.getElementById('ocrText').textContent = data.ocr_text || '(empty)';

        const sigList = document.getElementById('signalsList');
        sigList.innerHTML = '';
        (data.key_signals || []).forEach(s => {
          const li = document.createElement('li'); li.textContent = s; sigList.appendChild(li);
        });

        const tbody = document.getElementById('featuresBody');
        tbody.innerHTML = '';
        Object.entries(data.features || {}).forEach(([k, v]) => {
          const tr = document.createElement('tr');
          tr.innerHTML = `<td>${k}</td><td>${v}</td>`;
          tbody.appendChild(tr);
        });

        card.classList.remove('hidden');
        status.textContent = '';
      } catch (e) {
        err.textContent = 'Error: ' + e.message;
        err.classList.remove('hidden');
        status.textContent = '';
      } finally {
        btn.disabled = false;
      }
    }
  </script>
</body>
</html>
"""


class DemoHandler(BaseHTTPRequestHandler):
    def _send_json(self, code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path.startswith("/artifacts/"):
            fname = os.path.basename(parsed.path)
            fpath = os.path.join(LIVE_DEMO_DIR, fname)
            if os.path.isfile(fpath):
                ctype, _ = mimetypes.guess_type(fpath)
                with open(fpath, "rb") as f:
                    data = f.read()
                self.send_response(200)
                self.send_header("Content-Type", ctype or "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

        self.send_error(404, "Not found")

    def do_POST(self):
        if self.path != "/api/predict":
            self.send_error(404, "Not found")
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            url = (payload.get("url") or "").strip()
            if not url:
                self._send_json(400, {"error": "URL is required"})
                return

            result = predict_url(
                url,
                model_path=os.path.join(PROJECT_ROOT, "results", "final_model.pkl"),
                metrics_path=os.path.join(PROJECT_ROOT, "results", "training_metrics.json"),
                artifacts_dir=LIVE_DEMO_DIR,
            )
            if result.get("screenshot_path"):
                result["screenshot_url"] = "/artifacts/" + os.path.basename(result["screenshot_path"])
            if result.get("logo_path"):
                result["logo_url"] = "/artifacts/" + os.path.basename(result["logo_path"])
            self._send_json(200, result)
        except Exception as e:
            traceback.print_exc()
            self._send_json(500, {"error": str(e)})

    def log_message(self, format, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description="Start live phishing detector web demo")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()

    os.makedirs(LIVE_DEMO_DIR, exist_ok=True)
    server = ThreadingHTTPServer((args.host, args.port), DemoHandler)
    print(f"Live Phishing Detector Demo running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down demo server.")
        server.server_close()


if __name__ == "__main__":
    main()

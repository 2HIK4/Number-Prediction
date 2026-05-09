import json
import os
import pickle
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np


HOST = "127.0.0.1"
PORT = 8000
NETWORK_NAME = "np_64n_4l_2"
NETWORK_PATH = os.path.join("saved_networks", NETWORK_NAME + ".pkl")


class Neuron:
    def __init__(self, numberofinputs):
        self.weights = np.random.randn(numberofinputs) * 0.1
        self.bias = np.random.randn() * 0.1
        self.output = 0.0
        self.input = 0.0
        self.last_inputs = None
        self.delta = 0.0

    def activate(self, inputs):
        self.last_inputs = inputs
        self.input = np.dot(inputs, self.weights) + self.bias
        self.output = sigmoid(self.input)
        return self.output

    def activate_raw(self, inputs):
        self.last_inputs = inputs
        self.input = np.dot(inputs, self.weights) + self.bias
        self.output = self.input
        return self.output


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def softmax(np_array):
    e_x = np.exp(np_array - np.max(np_array))
    return e_x / e_x.sum()


def load_network():
    with open(NETWORK_PATH, "rb") as file:
        hidden_layers, output_neurons, accuracy = pickle.load(file)
    return hidden_layers, output_neurons, accuracy


def forward_pass(input_data, hidden_layers, output_neurons):
    current_inputs = input_data

    for layer in hidden_layers:
        for neuron in layer:
            neuron.activate(current_inputs)
        current_inputs = np.array([neuron.output for neuron in layer])

    for neuron in output_neurons:
        neuron.activate_raw(current_inputs)

    return softmax(np.array([neuron.output for neuron in output_neurons]))


def pixels_to_inputs(pixels):
    input_data = np.array(pixels, dtype=float)

    if input_data.shape[0] != 784:
        raise ValueError("Expected 784 pixels from the drawing canvas.")

    input_data = np.clip(input_data, 0.0, 1.0)
    return input_data, bool(np.max(input_data) < 0.02)


def predict_from_pixels(pixels):
    input_data, is_blank = pixels_to_inputs(pixels)

    if is_blank:
        return {
            "prediction": None,
            "confidence": [0.0] * 10,
            "blank": True,
        }

    output = forward_pass(input_data, HIDDEN_LAYERS, OUTPUT_NEURONS)
    prediction = int(np.argmax(output))

    return {
        "prediction": prediction,
        "confidence": [float(value) for value in output],
        "blank": False,
    }


HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Digit Prediction</title>
  <style>
    * {
      box-sizing: border-box;
    }

    body {
      margin: 0;
      min-height: 100vh;
      background: #f4f6f8;
      color: #151a22;
      font-family: Arial, Helvetica, sans-serif;
    }

    .app {
      width: min(1120px, calc(100vw - 32px));
      margin: 0 auto;
      padding: 32px 0;
    }

    header {
      display: flex;
      align-items: end;
      justify-content: space-between;
      gap: 16px;
      margin-bottom: 20px;
    }

    h1 {
      margin: 0;
      font-size: 28px;
      font-weight: 700;
    }

    .status {
      min-width: 150px;
      color: #4d5a6a;
      font-size: 14px;
      text-align: right;
    }

    .workspace {
      display: grid;
      grid-template-columns: minmax(320px, 440px) 1fr;
      gap: 24px;
      align-items: start;
    }

    .panel {
      background: #ffffff;
      border: 1px solid #d9dee7;
      border-radius: 8px;
      padding: 18px;
      box-shadow: 0 12px 28px rgba(20, 30, 45, 0.08);
    }

    canvas {
      display: block;
      width: 100%;
      aspect-ratio: 1;
      background: #ffffff;
      border: 2px solid #1d2633;
      border-radius: 8px;
      touch-action: none;
      cursor: crosshair;
    }

    .toolbar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-top: 14px;
    }

    button {
      appearance: none;
      border: 1px solid #1d2633;
      border-radius: 6px;
      background: #1d2633;
      color: #ffffff;
      min-height: 40px;
      padding: 0 16px;
      font-size: 15px;
      font-weight: 700;
      cursor: pointer;
    }

    button:hover {
      background: #303c4f;
    }

    .prediction {
      display: flex;
      align-items: baseline;
      gap: 10px;
      font-size: 16px;
      color: #4d5a6a;
    }

    .prediction strong {
      color: #0f766e;
      font-size: 42px;
      line-height: 1;
    }

    .chart {
      display: grid;
      gap: 10px;
    }

    .bar-row {
      display: grid;
      grid-template-columns: 30px 1fr 58px;
      gap: 12px;
      align-items: center;
      min-height: 34px;
    }

    .digit {
      font-weight: 700;
      font-size: 18px;
      text-align: center;
    }

    .track {
      height: 18px;
      background: #e7ebf0;
      border-radius: 999px;
      overflow: hidden;
    }

    .fill {
      width: 0%;
      height: 100%;
      background: #2563eb;
      border-radius: 999px;
      transition: width 90ms linear, background-color 90ms linear;
    }

    .percent {
      color: #4d5a6a;
      font-variant-numeric: tabular-nums;
      text-align: right;
      font-size: 14px;
    }

    .bar-row.winner .digit,
    .bar-row.winner .percent {
      color: #0f766e;
    }

    .bar-row.winner .fill {
      background: #0f766e;
    }

    @media (max-width: 820px) {
      .workspace {
        grid-template-columns: 1fr;
      }

      header {
        align-items: start;
        flex-direction: column;
      }

      .status {
        text-align: left;
      }
    }
  </style>
</head>
<body>
  <main class="app">
    <header>
      <h1>Draw a digit</h1>
      <div class="status" id="status">Ready</div>
    </header>

    <section class="workspace">
      <div class="panel">
        <canvas id="draw-canvas" width="280" height="280" aria-label="Drawing canvas"></canvas>
        <div class="toolbar">
          <button id="clear-button" type="button">Clear</button>
          <div class="prediction">
            Prediction
            <strong id="prediction">-</strong>
          </div>
        </div>
      </div>

      <div class="panel">
        <div class="chart" id="chart"></div>
      </div>
    </section>
  </main>

  <script>
    const canvas = document.getElementById("draw-canvas");
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    const chart = document.getElementById("chart");
    const predictionEl = document.getElementById("prediction");
    const statusEl = document.getElementById("status");
    const clearButton = document.getElementById("clear-button");

    let drawing = false;
    let lastPoint = null;
    let predictTimer = null;
    let requestInFlight = false;
    let predictionQueued = false;
    let lastPredictionTime = 0;
    const predictionInterval = 90;

    function makeChart() {
      for (let digit = 0; digit <= 9; digit += 1) {
        const row = document.createElement("div");
        row.className = "bar-row";
        row.dataset.digit = String(digit);
        row.innerHTML = `
          <div class="digit">${digit}</div>
          <div class="track"><div class="fill"></div></div>
          <div class="percent">0.0%</div>
        `;
        chart.appendChild(row);
      }
    }

    function resetCanvas() {
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      updateChart(Array(10).fill(0), null);
      predictionEl.textContent = "-";
      statusEl.textContent = "Ready";
    }

    function canvasPoint(event) {
      const rect = canvas.getBoundingClientRect();
      const source = event.touches ? event.touches[0] : event;
      return {
        x: (source.clientX - rect.left) * (canvas.width / rect.width),
        y: (source.clientY - rect.top) * (canvas.height / rect.height)
      };
    }

    function drawLine(from, to) {
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.strokeStyle = "#000000";
      ctx.lineWidth = 22;
      ctx.beginPath();
      ctx.moveTo(from.x, from.y);
      ctx.lineTo(to.x, to.y);
      ctx.stroke();
    }

    function startDrawing(event) {
      event.preventDefault();
      drawing = true;
      lastPoint = canvasPoint(event);
      drawLine(lastPoint, lastPoint);
      requestPredictionNow();
    }

    function keepDrawing(event) {
      if (!drawing) return;
      event.preventDefault();
      const point = canvasPoint(event);
      drawLine(lastPoint, point);
      lastPoint = point;
      schedulePrediction();
    }

    function stopDrawing() {
      if (!drawing) return;
      drawing = false;
      lastPoint = null;
      requestPredictionNow();
    }

    function schedulePrediction() {
      const elapsed = Date.now() - lastPredictionTime;
      const delay = Math.max(0, predictionInterval - elapsed);

      window.clearTimeout(predictTimer);
      predictTimer = window.setTimeout(requestPredictionNow, delay);
    }

    function requestPredictionNow() {
      if (requestInFlight) {
        predictionQueued = true;
        return;
      }

      sendPrediction();
    }

    async function sendPrediction() {
      const pixels = getNetworkInput();
      requestInFlight = true;
      predictionQueued = false;
      lastPredictionTime = Date.now();
      statusEl.textContent = "Predicting";

      try {
        const response = await fetch("/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ pixels })
        });

        if (!response.ok) {
          throw new Error("Prediction failed");
        }

        const result = await response.json();
        updateChart(result.confidence, result.prediction);
        predictionEl.textContent = result.prediction === null ? "-" : result.prediction;
        statusEl.textContent = result.blank ? "Ready" : "Live";
      } catch (error) {
        statusEl.textContent = "Error";
      } finally {
        requestInFlight = false;

        if (predictionQueued || drawing) {
          schedulePrediction();
        }
      }
    }

    function updateChart(confidence, prediction) {
      const rows = chart.querySelectorAll(".bar-row");

      rows.forEach((row, index) => {
        const value = confidence[index] || 0;
        const percent = Math.max(0, Math.min(100, value * 100));
        row.querySelector(".fill").style.width = `${percent}%`;
        row.querySelector(".percent").textContent = `${percent.toFixed(1)}%`;
        row.classList.toggle("winner", prediction === index);
      });
    }

    function getNetworkInput() {
      const full = ctx.getImageData(0, 0, canvas.width, canvas.height);
      const data = full.data;
      let minX = canvas.width;
      let minY = canvas.height;
      let maxX = -1;
      let maxY = -1;

      for (let y = 0; y < canvas.height; y += 1) {
        for (let x = 0; x < canvas.width; x += 1) {
          const index = (y * canvas.width + x) * 4;
          const gray = (data[index] + data[index + 1] + data[index + 2]) / 3;

          if (gray < 245) {
            minX = Math.min(minX, x);
            minY = Math.min(minY, y);
            maxX = Math.max(maxX, x);
            maxY = Math.max(maxY, y);
          }
        }
      }

      if (maxX < 0 || maxY < 0) {
        return Array(784).fill(0);
      }

      const cropWidth = maxX - minX + 1;
      const cropHeight = maxY - minY + 1;
      const scale = 20 / Math.max(cropWidth, cropHeight);
      const targetWidth = Math.max(1, Math.round(cropWidth * scale));
      const targetHeight = Math.max(1, Math.round(cropHeight * scale));
      const left = Math.floor((28 - targetWidth) / 2);
      const top = Math.floor((28 - targetHeight) / 2);

      const small = document.createElement("canvas");
      small.width = 28;
      small.height = 28;
      const smallCtx = small.getContext("2d", { willReadFrequently: true });
      smallCtx.fillStyle = "#ffffff";
      smallCtx.fillRect(0, 0, 28, 28);
      smallCtx.drawImage(
        canvas,
        minX,
        minY,
        cropWidth,
        cropHeight,
        left,
        top,
        targetWidth,
        targetHeight
      );

      const smallData = smallCtx.getImageData(0, 0, 28, 28).data;
      const pixels = [];

      for (let i = 0; i < smallData.length; i += 4) {
        const gray = (smallData[i] + smallData[i + 1] + smallData[i + 2]) / 3;
        pixels.push((255 - gray) / 255);
      }

      return pixels;
    }

    canvas.addEventListener("pointerdown", startDrawing);
    canvas.addEventListener("pointermove", keepDrawing);
    window.addEventListener("pointerup", stopDrawing);
    canvas.addEventListener("touchstart", startDrawing, { passive: false });
    canvas.addEventListener("touchmove", keepDrawing, { passive: false });
    window.addEventListener("touchend", stopDrawing);

    clearButton.addEventListener("click", resetCanvas);

    makeChart();
    resetCanvas();
  </script>
</body>
</html>
"""


class DigitPredictionHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in ("/", "/index.html"):
            self.send_error(404)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(HTML.encode("utf-8"))

    def do_POST(self):
        if self.path != "/predict":
            self.send_error(404)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length))
            result = predict_from_pixels(payload["pixels"])
            body = json.dumps(result).encode("utf-8")

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except Exception as exc:
            body = json.dumps({"error": str(exc)}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def log_message(self, format, *args):
        return


if __name__ == "__main__":
    HIDDEN_LAYERS, OUTPUT_NEURONS, ACCURACY = load_network()
    print(f"Loaded {NETWORK_PATH}")
    print(f"Network accuracy saved in file: {ACCURACY:.2%}")
    print(f"Open http://{HOST}:{PORT}")

    server = ThreadingHTTPServer((HOST, PORT), DigitPredictionHandler)
    server.serve_forever()

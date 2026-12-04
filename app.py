import os

# Must be set BEFORE keras is imported
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import pickle

import numpy as np
from flask import Flask, jsonify, render_template_string, request

# --------------------------------------------------------------------------
# CONFIG - edit these to match your dataset
# --------------------------------------------------------------------------
MODEL_PATH = os.environ.get("MODEL_PATH", "ANN.pkl")  # put the .pkl next to app.py

# Your model takes 10 inputs. Rename these to your real column names, in the
# SAME ORDER as the training data.
FEATURES = [
    "Feature 1", "Feature 2", "Feature 3", "Feature 4", "Feature 5",
    "Feature 6", "Feature 7", "Feature 8", "Feature 9", "Feature 10",
]
POSITIVE_LABEL = "Positive"   # shown when probability >= threshold
NEGATIVE_LABEL = "Negative"   # shown when probability <  threshold
THRESHOLD = 0.5
APP_TITLE = "Neural Predictor"

# --------------------------------------------------------------------------
# Load model once at startup
# --------------------------------------------------------------------------
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

N_FEATURES = len(FEATURES)

# --- Pull weights out once and run the forward pass in pure NumPy. ---
# This avoids model.predict() (XLA / tf.function compile), which is what
# crashes small Render instances and produces an empty response.
LAYERS = []
for layer in model.layers:
    w = layer.get_weights()
    if len(w) == 2:  # Dense: kernel, bias
        act = getattr(layer.activation, "__name__", "linear")
        LAYERS.append((w[0].astype("float32"), w[1].astype("float32"), act))

del model  # free TensorFlow memory


def _activate(z, name):
    if name == "relu":
        return np.maximum(z, 0)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-z))
    if name == "tanh":
        return np.tanh(z)
    if name == "softmax":
        e = np.exp(z - z.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)
    return z


def forward(x):
    for W, b, act in LAYERS:
        x = _activate(x @ W + b, act)
    return x


app = Flask(__name__)

# --------------------------------------------------------------------------
# UI (HTML + CSS + JS in one template)
# --------------------------------------------------------------------------
PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ title }}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap" rel="stylesheet">
<style>
  :root{
    --bg-1:#070816;
    --bg-2:#0d1033;
    --violet:#8b5cf6;
    --indigo:#6366f1;
    --cyan:#22d3ee;
    --pink:#f472b6;
    --green:#34d399;
    --red:#fb7185;
    --text:#eef0ff;
    --muted:#9aa0c7;
    --glass:rgba(255,255,255,.06);
    --glass-border:rgba(255,255,255,.14);
  }
  *{box-sizing:border-box;margin:0;padding:0}
  html{scroll-behavior:smooth}
  body{
    min-height:100vh;
    font-family:'Inter',system-ui,sans-serif;
    color:var(--text);
    background:
      radial-gradient(1200px 700px at 10% -10%, #2b1b6b 0%, transparent 60%),
      radial-gradient(900px 600px at 100% 0%, #0b3a5c 0%, transparent 55%),
      radial-gradient(900px 700px at 50% 120%, #4a1d6b 0%, transparent 60%),
      linear-gradient(160deg,var(--bg-1),var(--bg-2));
    background-attachment:fixed;
    overflow-x:hidden;
    padding:48px 18px 60px;
  }

  /* ---- animated background ---- */
  .grid-bg{
    position:fixed;inset:0;z-index:0;pointer-events:none;
    background-image:
      linear-gradient(rgba(255,255,255,.04) 1px,transparent 1px),
      linear-gradient(90deg,rgba(255,255,255,.04) 1px,transparent 1px);
    background-size:48px 48px;
    mask-image:radial-gradient(ellipse at center,#000 30%,transparent 75%);
    -webkit-mask-image:radial-gradient(ellipse at center,#000 30%,transparent 75%);
  }
  .orb{
    position:fixed;border-radius:50%;filter:blur(80px);opacity:.55;z-index:0;pointer-events:none;
    animation:float 18s ease-in-out infinite;
  }
  .orb.o1{width:420px;height:420px;background:var(--violet);top:-120px;left:-100px}
  .orb.o2{width:380px;height:380px;background:var(--cyan);bottom:-140px;right:-100px;animation-delay:-6s;opacity:.35}
  .orb.o3{width:300px;height:300px;background:var(--pink);top:45%;left:60%;animation-delay:-11s;opacity:.25}
  @keyframes float{
    0%,100%{transform:translate(0,0) scale(1)}
    33%{transform:translate(50px,-40px) scale(1.12)}
    66%{transform:translate(-40px,50px) scale(.94)}
  }

  /* ---- layout ---- */
  .wrap{position:relative;z-index:1;max-width:980px;margin:0 auto}
  header{text-align:center;margin-bottom:34px}
  .badge{
    display:inline-flex;align-items:center;gap:8px;
    padding:7px 16px;border-radius:999px;
    background:var(--glass);border:1px solid var(--glass-border);
    backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);
    font-size:.78rem;letter-spacing:.14em;text-transform:uppercase;color:var(--muted);
  }
  .dot{width:8px;height:8px;border-radius:50%;background:var(--green);box-shadow:0 0 12px var(--green);animation:pulse 2s infinite}
  @keyframes pulse{50%{opacity:.35}}
  h1{
    font-family:'Space Grotesk',sans-serif;
    font-size:clamp(2.2rem,6vw,3.8rem);
    line-height:1.08;margin:18px 0 12px;font-weight:700;
    background:linear-gradient(90deg,#fff 0%,#c4b5fd 35%,var(--cyan) 70%,var(--pink) 100%);
    background-size:200% auto;
    -webkit-background-clip:text;background-clip:text;color:transparent;
    animation:shine 8s linear infinite;
  }
  @keyframes shine{to{background-position:200% center}}
  header p{color:var(--muted);max-width:560px;margin:0 auto;line-height:1.6}

  .card{
    background:var(--glass);
    border:1px solid var(--glass-border);
    border-radius:26px;
    padding:30px;
    backdrop-filter:blur(22px);-webkit-backdrop-filter:blur(22px);
    box-shadow:0 30px 80px -20px rgba(0,0,0,.6), inset 0 1px 0 rgba(255,255,255,.12);
  }
  .card-head{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:22px}
  .card-head h2{font-family:'Space Grotesk',sans-serif;font-size:1.25rem;font-weight:600}
  .chips{display:flex;gap:10px;flex-wrap:wrap}
  .chip{
    cursor:pointer;border:1px solid var(--glass-border);background:rgba(255,255,255,.05);
    color:var(--text);padding:8px 14px;border-radius:12px;font-size:.82rem;font-family:inherit;
    transition:.2s;
  }
  .chip:hover{background:rgba(255,255,255,.12);transform:translateY(-1px)}

  form{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:18px}
  .field{position:relative}
  .field label{display:block;font-size:.76rem;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);margin:0 0 8px 4px}
  .field input{
    width:100%;padding:14px 16px;border-radius:14px;
    background:rgba(8,10,34,.55);
    border:1px solid var(--glass-border);
    color:var(--text);font-size:1rem;font-family:inherit;outline:none;
    transition:border-color .2s, box-shadow .2s, background .2s;
  }
  .field input::placeholder{color:#5d6395}
  .field input:focus{
    border-color:var(--violet);
    background:rgba(8,10,34,.8);
    box-shadow:0 0 0 4px rgba(139,92,246,.22), 0 0 24px rgba(34,211,238,.15);
  }
  input[type=number]::-webkit-inner-spin-button{opacity:.3}

  .actions{grid-column:1/-1;margin-top:10px;display:flex;justify-content:center}
  .btn{
    position:relative;overflow:hidden;cursor:pointer;border:0;
    padding:16px 46px;border-radius:16px;
    font-family:'Space Grotesk',sans-serif;font-weight:600;font-size:1.05rem;letter-spacing:.03em;color:#fff;
    background:linear-gradient(135deg,var(--violet),var(--indigo) 45%,var(--cyan));
    background-size:160% 160%;
    box-shadow:0 14px 40px -10px rgba(99,102,241,.8);
    transition:transform .2s, box-shadow .2s, background-position .5s;
  }
  .btn:hover{transform:translateY(-3px);background-position:100% 0;box-shadow:0 20px 50px -10px rgba(34,211,238,.55)}
  .btn:active{transform:translateY(0)}
  .btn[disabled]{opacity:.7;cursor:wait}

  /* ---- result ---- */
  #result{display:none;margin-top:28px;animation:rise .6s cubic-bezier(.2,.8,.2,1)}
  @keyframes rise{from{opacity:0;transform:translateY(20px)}to{opacity:1;transform:none}}
  .res{
    display:flex;align-items:center;justify-content:center;gap:36px;flex-wrap:wrap;
    padding:28px;border-radius:22px;
    background:linear-gradient(135deg,rgba(139,92,246,.14),rgba(34,211,238,.08));
    border:1px solid var(--glass-border);
  }
  .gauge{position:relative;width:170px;height:170px}
  .gauge svg{transform:rotate(-90deg)}
  .gauge .track{stroke:rgba(255,255,255,.1)}
  .gauge .bar{transition:stroke-dashoffset 1.2s cubic-bezier(.2,.8,.2,1)}
  .gauge .pct{
    position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;
    font-family:'Space Grotesk',sans-serif;font-size:2.1rem;font-weight:700;
  }
  .gauge .pct small{font-size:.68rem;font-weight:500;color:var(--muted);letter-spacing:.14em;text-transform:uppercase}
  .verdict{text-align:left}
  .verdict .lbl{font-size:.78rem;letter-spacing:.14em;text-transform:uppercase;color:var(--muted)}
  .verdict .val{font-family:'Space Grotesk',sans-serif;font-size:2.4rem;font-weight:700;margin:4px 0}
  .verdict .val.pos{color:var(--green);text-shadow:0 0 30px rgba(52,211,153,.5)}
  .verdict .val.neg{color:var(--red);text-shadow:0 0 30px rgba(251,113,133,.5)}
  .verdict .raw{color:var(--muted);font-size:.9rem}
  .error{color:var(--red);text-align:center;margin-top:18px;display:none}

  footer{text-align:center;margin-top:30px;color:#6f75a8;font-size:.82rem}

  @media (max-width:560px){
    .card{padding:20px;border-radius:20px}
    .verdict{text-align:center}
  }
</style>
</head>
<body>
  <div class="grid-bg"></div>
  <div class="orb o1"></div><div class="orb o2"></div><div class="orb o3"></div>

  <div class="wrap">
    <header>
      <span class="badge"><span class="dot"></span> Deep Learning &middot; Live Model</span>
      <h1>{{ title }}</h1>
      <p>Enter the {{ features|length }} input values below and our artificial neural network will instantly estimate the outcome.</p>
    </header>

    <div class="card">
      <div class="card-head">
        <h2>Input features</h2>
        <div class="chips">
          <button type="button" class="chip" id="randomBtn">&#127922; Random values</button>
          <button type="button" class="chip" id="clearBtn">&#10005; Clear</button>
        </div>
      </div>

      <form id="form" autocomplete="off">
        {% for f in features %}
        <div class="field">
          <label for="f{{ loop.index0 }}">{{ f }}</label>
          <input type="number" step="any" id="f{{ loop.index0 }}" name="f{{ loop.index0 }}" placeholder="0.00" required>
        </div>
        {% endfor %}
        <div class="actions">
          <button class="btn" type="submit" id="submitBtn">Predict &rarr;</button>
        </div>
      </form>

      <div class="error" id="error"></div>

      <div id="result">
        <div class="res">
          <div class="gauge">
            <svg width="170" height="170" viewBox="0 0 170 170">
              <defs>
                <linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
                  <stop offset="0%" stop-color="#8b5cf6"/>
                  <stop offset="100%" stop-color="#22d3ee"/>
                </linearGradient>
              </defs>
              <circle class="track" cx="85" cy="85" r="72" fill="none" stroke-width="14"/>
              <circle class="bar" id="bar" cx="85" cy="85" r="72" fill="none" stroke="url(#g)"
                      stroke-width="14" stroke-linecap="round"
                      stroke-dasharray="452.39" stroke-dashoffset="452.39"/>
            </svg>
            <div class="pct"><span id="pct">0%</span><small>confidence</small></div>
          </div>
          <div class="verdict">
            <div class="lbl">Prediction</div>
            <div class="val" id="label">-</div>
            <div class="raw" id="raw"></div>
          </div>
        </div>
      </div>
    </div>

    <footer>Powered by Keras &middot; Flask &middot; Render</footer>
  </div>

<script>
  const N = {{ features|length }};
  const form = document.getElementById('form');
  const btn = document.getElementById('submitBtn');
  const errBox = document.getElementById('error');
  const resBox = document.getElementById('result');
  const CIRC = 452.39;

  function animateNumber(el, to){
    const start = performance.now(), dur = 1100;
    function tick(t){
      const p = Math.min((t - start) / dur, 1);
      const e = 1 - Math.pow(1 - p, 3);
      el.textContent = (to * e).toFixed(1) + '%';
      if (p < 1) requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  }

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    errBox.style.display = 'none';
    const values = [];
    for (let i = 0; i < N; i++) values.push(parseFloat(document.getElementById('f' + i).value));

    btn.disabled = true; btn.textContent = 'Analyzing...';
    try {
      const r = await fetch('/predict', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({features: values})
      });
      const txt = await r.text();
      let d;
      try { d = JSON.parse(txt); }
      catch (_) { throw new Error('Server returned an empty/invalid response (status ' + r.status + '). Check Render logs.'); }
      if (!r.ok) throw new Error(d.error || 'Prediction failed');

      resBox.style.display = 'block';
      const conf = d.confidence * 100;
      const label = document.getElementById('label');
      label.textContent = d.label;
      label.className = 'val ' + (d.prediction === 1 ? 'pos' : 'neg');
      document.getElementById('raw').textContent = 'Raw sigmoid output: ' + d.probability.toFixed(4);

      const bar = document.getElementById('bar');
      bar.style.strokeDashoffset = CIRC;
      requestAnimationFrame(() => requestAnimationFrame(() => {
        bar.style.strokeDashoffset = CIRC * (1 - d.confidence);
      }));
      animateNumber(document.getElementById('pct'), conf);
      resBox.scrollIntoView({behavior: 'smooth', block: 'center'});
    } catch (err) {
      errBox.textContent = err.message;
      errBox.style.display = 'block';
    } finally {
      btn.disabled = false; btn.innerHTML = 'Predict &rarr;';
    }
  });

  document.getElementById('randomBtn').onclick = () => {
    for (let i = 0; i < N; i++)
      document.getElementById('f' + i).value = (Math.random() * 2 - 1).toFixed(3);
  };
  document.getElementById('clearBtn').onclick = () => {
    form.reset(); resBox.style.display = 'none'; errBox.style.display = 'none';
  };
</script>
</body>
</html>
"""


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.route("/")
def home():
    return render_template_string(PAGE, title=APP_TITLE, features=FEATURES)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        values = data.get("features", [])
        if len(values) != N_FEATURES:
            return jsonify(error=f"Expected {N_FEATURES} values, got {len(values)}."), 400

        x = np.array([values], dtype="float32")
        if not np.isfinite(x).all():
            return jsonify(error="Please fill every field with a valid number."), 400

        prob = float(forward(x).reshape(-1)[0])
        pred = int(prob >= THRESHOLD)
        confidence = prob if pred == 1 else 1 - prob
        return jsonify(
            probability=prob,
            prediction=pred,
            label=POSITIVE_LABEL if pred == 1 else NEGATIVE_LABEL,
            confidence=confidence,
        )
    except Exception as exc:  # keep the UI friendly
        return jsonify(error=f"Server error: {exc}"), 500


@app.route("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)

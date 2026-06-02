# AI Cyber Threat Detection — Web Application
### Flask + Python + Machine Learning

---

## 🚀 How to Run

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Start the web server
```bash
python app.py
```

### Step 3 — Open in browser
```
http://127.0.0.1:5000
```

---

## 📄 Pages

| URL | Description |
|---|---|
| `/` | Main detect page — train model, analyse packets |
| `/dashboard` | Live dashboard with charts and detection log |

---

## 🔄 How to Use

1. **Train the Model** — Click "Train Model" on the homepage (takes ~5 sec)
2. **Quick Presets** — Click any preset button to auto-fill packet fields
3. **Analyse** — Click "Analyse Packet" to get instant AI detection result
4. **Simulate** — Click "Run 10 Packets" to auto-inspect mixed traffic
5. **Dashboard** — Go to `/dashboard` to see live charts and stats

---

## 🔴 Threats Detected

- DoS Attack
- Port Scan
- Brute Force Login
- SQL Injection
- XSS Attack
- Normal Traffic (no threat)

---

## 📁 Structure

```
cyber_web/
├── app.py              ← Flask web server
├── requirements.txt
├── README.md
├── templates/
│   ├── index.html      ← Detection page
│   └── dashboard.html  ← Dashboard page
└── modules/            ← ML pipeline (same as CLI version)
```

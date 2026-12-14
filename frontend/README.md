# KRISHI-INTELLIGENCE Web Dashboard

AI farm advisory and market intelligence prototype for Indian agriculture, built with **React 19**, **Vite**, **Tailwind CSS**, and **Recharts**.

## Overview

The dashboard provides a unified interface for smallholder farmers, agronomists, and extension workers:

1. **Disease Detector (Tab 1)**: Drag-and-drop crop leaf diagnosis with MobileNetV3 CNN, Grad-CAM attention heatmaps, confidence warnings, and automatic TNAU management advisory for supported crops (Tomato, Potato, Maize).
2. **Price Forecast (Tab 2)**: 7-day commodity price forecast replay and error analysis against persistence baselines across 9 major crops using Residual LSTM models.
3. **Advisory Chat (Tab 3)**: Agronomic chatbot grounded strictly in the TNAU Crop Production Guides (2020), with safety filters, banned active ingredient suppression, and multi-lingual support.
4. **Farm Profile (Tab 4)**: Local browser-persisted profile for farm details, soil types, crop focus, and preferred language.

---

## Getting Started

### Prerequisites

- **Node.js** v18+ (tested with v22.11 LTS)
- **npm** v9+ (or pnpm / yarn)
- KRISHI-INTELLIGENCE backend running on `http://127.0.0.1:8000`

### 1. Install Dependencies

```bash
cd frontend
npm install --legacy-peer-deps
```

### 2. Configure Backend URL (Optional)

By default, the client connects to `http://127.0.0.1:8000`. You can configure a custom backend URL by creating a `.env` file in `frontend/`:

```env
VITE_API_URL=http://127.0.0.1:8000
```

### 3. Run Development Server

```bash
npm run dev
```

The frontend will start on [http://localhost:5173](http://localhost:5173).

### 4. Build for Production

```bash
npm run build
```

The compiled output will be generated in `frontend/dist/`.

---

## Design System & Palette

- **Sidebar**: 240px wide, Deep Forest Green (`#1A6B3C`), Gold active left border (`#F5A623`)
- **Page Background**: `#FAFAF8`
- **Typography & Text**: Clean sans-serif, Text color `#1C1C1E`
- **Cards**: 16px border-radius, soft elevation shadow, pure white background
- **No Emoji**: Strict adherence to professional iconography using Lucide SVG icons
- **Supported Languages**: English (`en`), Hindi (`hi`), Marathi (`mr`), Tamil (`ta`), Telugu (`te`), Kannada (`kn`), Bengali (`bn`)

/**
 * KRISHI-INTELLIGENCE API Client
 * Base URL: http://127.0.0.1:8000 (configurable via VITE_API_URL)
 */

export const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000';

export interface HealthResponse {
  status: string;
  service: string;
  cnn_loaded: boolean;
  cnn_checkpoint_val_acc: number | null;
  number_of_classes: number | null;
  number_of_chunks: number;
  price_models_loaded: number;
  advisory_ready: boolean;
  kb_chunks: number;
  gemini_configured: boolean;
}

export interface PredictionItem {
  class_name: string;
  probability: number;
}

export interface DiseasePredictResponse {
  predictions: PredictionItem[];
  heatmap_base64: string;
  low_confidence: boolean;
}

export interface ForecastItem {
  day_offset: number;
  predicted_price_rs: number;
}

export interface PriceForecastResponse {
  crop: string;
  model: string;
  data_as_of: string;
  forecast_start_date: string;
  last_observed_price_rs: number;
  forecast: ForecastItem[];
  actual_next_7_days_rs: number[];
  persistence_forecast_rs: number[];
  window_mape_model_pct: number;
  window_mape_persistence_pct: number;
  typical_error_pct_by_day: number[];
  test_mape_model_pct: number;
  test_mape_persistence_pct: number;
  test_mape_arima_pct: number;
  test_directional_accuracy_pct: number;
  arima_note: string;
  disclaimer: string;
}

export interface SourceItem {
  label: string;
  source: string;
  pages: string;
  score: number;
}

export interface AdvisoryChatRequest {
  question?: string;
  crop?: string;
  disease_class?: string;
  language?: string;
}

export interface AdvisoryChatResponse {
  answer: string;
  language: string;
  crop?: string | null;
  topic: string;
  refused: boolean;
  refusal_reason?: string | null;
  sources: SourceItem[];
  blocked_lines_removed: number;
  model_used?: string | null;
  disclaimer: string;
  cached: boolean;
  specific_guidance?: boolean | null;
  removed_lines?: Array<{ line: string; active: string }>;
}

/**
 * Strips data URL prefix if present so backend receives clean base64 string
 */
export function sanitizeBase64(b64: string): string {
  const commaIdx = b64.indexOf(',');
  if (commaIdx !== -1 && b64.slice(0, commaIdx).includes('base64')) {
    return b64.slice(commaIdx + 1);
  }
  return b64.trim();
}

/**
 * Centralized fetch handler with user-friendly errors
 */
async function apiFetch<T>(endpoint: string, options?: RequestInit): Promise<T> {
  const url = `${API_BASE_URL}${endpoint}`;
  try {
    const res = await fetch(url, {
      ...options,
      headers: {
        'Content-Type': 'application/json',
        ...options?.headers,
      },
    });

    if (!res.ok) {
      let errorMessage = `Server error (${res.status})`;
      try {
        const errorJson = await res.json();
        if (errorJson.detail) {
          errorMessage = typeof errorJson.detail === 'string' 
            ? errorJson.detail 
            : JSON.stringify(errorJson.detail);
        }
      } catch {
        // use default error message
      }
      throw new Error(errorMessage);
    }

    return (await res.json()) as T;
  } catch (err: any) {
    if (err.name === 'TypeError' && err.message?.includes('fetch')) {
      throw new Error('Unable to connect to KRISHI-INTELLIGENCE backend. Please ensure the server is running on http://127.0.0.1:8000.');
    }
    throw err;
  }
}

/**
 * GET /health
 */
export async function getHealth(): Promise<HealthResponse> {
  return apiFetch<HealthResponse>('/health');
}

/**
 * POST /api/v1/disease/predict
 */
export async function predictDisease(imageBase64: string): Promise<DiseasePredictResponse> {
  const cleanB64 = sanitizeBase64(imageBase64);
  return apiFetch<DiseasePredictResponse>('/api/v1/disease/predict', {
    method: 'POST',
    body: JSON.stringify({ image_b64: cleanB64 }),
  });
}

/**
 * GET /api/v1/price/forecast/{crop}
 */
export async function getPriceForecast(crop: string): Promise<PriceForecastResponse> {
  return apiFetch<PriceForecastResponse>(`/api/v1/price/forecast/${encodeURIComponent(crop.toLowerCase())}`);
}

/**
 * POST /api/v1/advisory/chat
 */
export async function advisoryChat(req: AdvisoryChatRequest): Promise<AdvisoryChatResponse> {
  const rawResponse = await apiFetch<AdvisoryChatResponse>('/api/v1/advisory/chat', {
    method: 'POST',
    body: JSON.stringify({
      question: req.question?.trim() || undefined,
      crop: req.crop?.toLowerCase().trim() || undefined,
      disease_class: req.disease_class?.trim() || undefined,
      language: req.language || 'en',
    }),
  });

  return {
    ...rawResponse,
    // Ensure missing specific_guidance field is normalized to null as required
    specific_guidance: rawResponse.specific_guidance !== undefined ? rawResponse.specific_guidance : null,
    sources: rawResponse.sources || [],
  };
}

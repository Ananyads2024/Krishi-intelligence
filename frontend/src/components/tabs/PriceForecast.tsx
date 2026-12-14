import React, { useState, useEffect } from 'react';
import { getPriceForecast, PriceForecastResponse } from '../../api/client';
import { SUPPORTED_CROPS, SupportedCrop } from '../../context/AppContext';
import { 
  ResponsiveContainer, 
  ComposedChart, 
  Line, 
  Area, 
  XAxis, 
  YAxis, 
  CartesianGrid, 
  Tooltip, 
  Legend 
} from 'recharts';
import { 
  TrendingUp, 
  AlertTriangle, 
  Loader2, 
  Calendar, 
  Scale, 
  Target, 
  Percent 
} from 'lucide-react';

export const PriceForecast: React.FC = () => {
  const [selectedCrop, setSelectedCrop] = useState<SupportedCrop>('tomato');
  const [data, setData] = useState<PriceForecastResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const fetchForecast = async (crop: SupportedCrop) => {
    setLoading(true);
    setError(null);
    try {
      const res = await getPriceForecast(crop);
      setData(res);
    } catch (err: any) {
      setError(err.message || `Unable to load price forecast for ${crop}.`);
      setData(null);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchForecast(selectedCrop);
  }, [selectedCrop]);

  // Compute chart points
  const chartData = data?.forecast.map((item, index) => {
    // Compute date from forecast_start_date + day_offset
    let dateLabel = `Day +${item.day_offset}`;
    if (data.forecast_start_date) {
      try {
        const baseDate = new Date(data.forecast_start_date);
        baseDate.setDate(baseDate.getDate() + item.day_offset);
        dateLabel = baseDate.toLocaleDateString('en-IN', {
          month: 'short',
          day: 'numeric',
        });
      } catch {
        // Fallback to offset
      }
    }

    const forecastVal = item.predicted_price_rs;
    const actualVal = data.actual_next_7_days_rs[index] ?? null;
    const persistVal = data.persistence_forecast_rs[index] ?? null;
    const errPct = data.typical_error_pct_by_day[index] ?? 0;

    const lowerBound = Math.round(forecastVal * (1 - errPct / 100) * 100) / 100;
    const upperBound = Math.round(forecastVal * (1 + errPct / 100) * 100) / 100;

    return {
      name: dateLabel,
      dayOffset: `Day +${item.day_offset}`,
      actual: actualVal,
      forecast: forecastVal,
      persistence: persistVal,
      error_band: [lowerBound, upperBound],
      lowerBound,
      upperBound,
      errorPct: errPct,
    };
  }) || [];

  return (
    <div className="space-y-6 max-w-5xl mx-auto">
      {/* Header and Crop Dropdown */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold text-[#1C1C1E]">
            Price Forecast & Historical Replay
          </h2>
          <p className="text-sm text-[#6E6E73] mt-0.5">
            National median price, replay of the last 7 days of data (as of 2026-04-20)
          </p>
        </div>

        {/* Crop Selector - Exactly 9 supported crops */}
        <div className="flex items-center gap-2">
          <label htmlFor="crop-select" className="text-xs font-semibold text-[#1C1C1E] whitespace-nowrap">
            Crop:
          </label>
          <select
            id="crop-select"
            value={selectedCrop}
            onChange={(e) => setSelectedCrop(e.target.value as SupportedCrop)}
            className="bg-white border border-[#D1D1D6] text-[#1C1C1E] text-sm font-medium rounded-xl px-3.5 py-2 shadow-xs focus:outline-none focus:ring-2 focus:ring-[#1A6B3C] cursor-pointer capitalize"
          >
            {SUPPORTED_CROPS.map((crop) => (
              <option key={crop} value={crop} className="capitalize">
                {crop}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Main Chart Card */}
      <div className="bg-white rounded-[16px] p-6 shadow-soft border border-[#E5E5E0] space-y-6">
        {loading ? (
          <div className="h-[360px] flex flex-col items-center justify-center space-y-2">
            <Loader2 className="w-7 h-7 animate-spin text-[#1A6B3C]" />
            <p className="text-sm text-[#6E6E73]">Loading forecast replay for {selectedCrop}...</p>
          </div>
        ) : error ? (
          <div className="p-6 rounded-xl bg-red-50 border border-red-200 text-red-700 text-sm flex items-start gap-3">
            <AlertTriangle className="w-5 h-5 text-red-600 shrink-0 mt-0.5" />
            <div>
              <p className="font-semibold">Unable to fetch forecast data</p>
              <p className="text-xs text-red-600 mt-1">{error}</p>
            </div>
          </div>
        ) : data ? (
          <>
            {/* Chart Legend / Summary */}
            <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[#E5E5E0] text-xs">
              <div className="flex items-center gap-2">
                <Calendar className="w-4 h-4 text-[#1A6B3C]" />
                <span className="font-medium text-[#1C1C1E]">
                  Base Date: {data.forecast_start_date}
                </span>
                <span className="text-[#6E6E73]">· 7-day projection window</span>
              </div>
              <div className="flex items-center gap-4 text-xs">
                <span className="flex items-center gap-1.5 font-medium text-[#1C1C1E]">
                  <span className="w-3 h-1 bg-[#1C1C1E] rounded-full inline-block" /> Actual Price
                </span>
                <span className="flex items-center gap-1.5 font-medium text-[#1A6B3C]">
                  <span className="w-3 h-1 bg-[#1A6B3C] rounded-full inline-block" /> Model Forecast
                </span>
                <span className="flex items-center gap-1.5 font-medium text-[#6E6E73]">
                  <span className="w-3 h-0.5 border-t border-dashed border-[#8E8E93] inline-block" /> Persistence Baseline
                </span>
              </div>
            </div>

            {/* Recharts Container */}
            <div className="h-[360px] w-full pt-2">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart
                  data={chartData}
                  margin={{ top: 10, right: 20, left: 10, bottom: 20 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#F0F0EE" vertical={false} />
                  <XAxis
                    dataKey="name"
                    stroke="#6E6E73"
                    tick={{ fontSize: 12, fill: '#6E6E73' }}
                    tickLine={false}
                    axisLine={{ stroke: '#E5E5E0' }}
                  />
                  <YAxis
                    stroke="#6E6E73"
                    tick={{ fontSize: 12, fill: '#6E6E73' }}
                    tickLine={false}
                    axisLine={{ stroke: '#E5E5E0' }}
                    domain={['auto', 'auto']}
                    unit=" ₹"
                  />
                  <Tooltip
                    content={({ active, payload, label }) => {
                      if (!active || !payload || !payload.length) return null;
                      const item = payload[0].payload;
                      return (
                        <div className="bg-white/95 backdrop-blur border border-[#E5E5E0] p-3 rounded-xl shadow-md text-xs space-y-1.5">
                          <p className="font-bold text-[#1C1C1E] border-b border-[#E5E5E0] pb-1">
                            {label} ({item.dayOffset})
                          </p>
                          <div className="space-y-1">
                            <div className="flex justify-between gap-4 text-[#1C1C1E]">
                              <span className="font-medium">Actual Price:</span>
                              <span className="font-mono font-semibold">₹{item.actual}</span>
                            </div>
                            <div className="flex justify-between gap-4 text-[#1A6B3C]">
                              <span className="font-medium">Model Forecast:</span>
                              <span className="font-mono font-semibold">₹{item.forecast}</span>
                            </div>
                            <div className="flex justify-between gap-4 text-[#6E6E73]">
                              <span className="font-medium">No-Change Baseline:</span>
                              <span className="font-mono font-semibold">₹{item.persistence}</span>
                            </div>
                            <div className="flex justify-between gap-4 text-[#D98F18] pt-1 border-t border-[#E5E5E0]">
                              <span>Typical Error Range:</span>
                              <span className="font-mono">±{item.errorPct}% (₹{item.lowerBound} - ₹{item.upperBound})</span>
                            </div>
                          </div>
                        </div>
                      );
                    }}
                  />
                  {/* Shaded band for typical error */}
                  <Area
                    type="monotone"
                    dataKey="error_band"
                    stroke="none"
                    fill="#1A6B3C"
                    fillOpacity={0.12}
                    name="Forecast Confidence Band"
                  />
                  {/* Actual prices line (solid dark) */}
                  <Line
                    type="monotone"
                    dataKey="actual"
                    stroke="#1C1C1E"
                    strokeWidth={2.5}
                    dot={{ r: 4, fill: '#1C1C1E', strokeWidth: 0 }}
                    name="Actual Price"
                  />
                  {/* Model forecast line (green) */}
                  <Line
                    type="monotone"
                    dataKey="forecast"
                    stroke="#1A6B3C"
                    strokeWidth={2.5}
                    dot={{ r: 4, fill: '#1A6B3C', strokeWidth: 0 }}
                    name="Model Forecast"
                  />
                  {/* Persistence baseline line (grey dashed) */}
                  <Line
                    type="monotone"
                    dataKey="persistence"
                    stroke="#8E8E93"
                    strokeWidth={2}
                    strokeDasharray="4 4"
                    dot={false}
                    name="Persistence Baseline"
                  />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          </>
        ) : null}
      </div>

      {/* Four Stat Cards */}
      {data && (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {/* Card 1: Last Observed Price */}
          <div className="bg-white rounded-[16px] p-5 shadow-soft border border-[#E5E5E0] space-y-1">
            <div className="flex items-center justify-between text-xs font-semibold text-[#6E6E73]">
              <span>Last Observed Price</span>
              <Scale className="w-4 h-4 text-[#1A6B3C]" />
            </div>
            <div className="text-2xl font-bold text-[#1C1C1E] tracking-tight">
              ₹{data.last_observed_price_rs}
            </div>
            <div className="text-[11px] text-[#6E6E73]">
              Median national mandi price
            </div>
          </div>

          {/* Card 2: Model Error (Held-out) */}
          <div className="bg-white rounded-[16px] p-5 shadow-soft border border-[#E5E5E0] space-y-1">
            <div className="flex items-center justify-between text-xs font-semibold text-[#6E6E73]">
              <span>Model Test MAPE</span>
              <Percent className="w-4 h-4 text-[#1A6B3C]" />
            </div>
            <div className="text-2xl font-bold text-[#1A6B3C] tracking-tight">
              {data.test_mape_model_pct}%
            </div>
            <div className="text-[11px] text-[#6E6E73]">
              Evaluated across 180 held-out windows
            </div>
          </div>

          {/* Card 3: No-Change Baseline Error */}
          <div className="bg-white rounded-[16px] p-5 shadow-soft border border-[#E5E5E0] space-y-1">
            <div className="flex items-center justify-between text-xs font-semibold text-[#6E6E73]">
              <span>No-Change Baseline MAPE</span>
              <Percent className="w-4 h-4 text-[#6E6E73]" />
            </div>
            <div className="text-2xl font-bold text-[#6E6E73] tracking-tight">
              {data.test_mape_persistence_pct}%
            </div>
            <div className="text-[11px] text-[#6E6E73]">
              Persistence benchmark error
            </div>
          </div>

          {/* Card 4: Directional Accuracy */}
          <div className="bg-white rounded-[16px] p-5 shadow-soft border border-[#E5E5E0] space-y-1">
            <div className="flex items-center justify-between text-xs font-semibold text-[#6E6E73]">
              <span>Directional Accuracy</span>
              <Target className="w-4 h-4 text-[#F5A623]" />
            </div>
            <div className="text-2xl font-bold text-[#1C1C1E] tracking-tight">
              {data.test_directional_accuracy_pct}%
            </div>
            <div className="text-[11px] text-[#6E6E73]">
              7-day price movement trend correctness
            </div>
          </div>
        </div>
      )}

      {/* Amber Disclaimer Note */}
      {data?.disclaimer && (
        <div className="p-4 rounded-[16px] bg-amber-50 border border-amber-300 text-amber-900 shadow-soft flex items-start gap-3">
          <AlertTriangle className="w-5 h-5 text-[#F5A623] shrink-0 mt-0.5" />
          <div className="text-xs leading-relaxed">
            <span className="font-bold">Important Notice: </span>
            {data.disclaimer}
          </div>
        </div>
      )}
    </div>
  );
};

'use client';

import { useMemo, useState } from 'react';
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { LineChart, Sparkles } from 'lucide-react';

interface TrainingCurvesChartProps {
  history: {
    epoch: number[];
    train_loss: number[];
    val_loss: number[];
    bleu?: number[];
    sari?: number[];
    token_f1?: number[];
  };
}

export function TrainingCurvesChart({ history }: TrainingCurvesChartProps) {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);

  const { trainPoints, valPoints, maxLoss, minLoss, chartWidth, chartHeight } = useMemo(() => {
    const epochs = history.epoch || [];
    const trLosses = history.train_loss || [];
    const vLosses = history.val_loss || [];

    if (epochs.length === 0 || trLosses.length === 0) {
      return { trainPoints: '', valPoints: '', maxLoss: 3.0, minLoss: 0.5, chartWidth: 520, chartHeight: 160 };
    }

    const allLosses = [...trLosses, ...vLosses].filter(v => typeof v === 'number');
    const max = Math.max(...allLosses, 2.5);
    const min = Math.min(...allLosses, 0.5);

    const w = 520;
    const h = 150;
    const padX = 45;
    const padY = 25;

    const scaleX = (idx: number) => {
      if (epochs.length <= 1) return padX + (w - padX * 2) / 2;
      return padX + (idx / (epochs.length - 1)) * (w - padX * 2);
    };

    const scaleY = (val: number) => {
      const range = max - min || 1;
      return h - padY - ((val - min) / range) * (h - padY * 2);
    };

    const trPts = trLosses.map((v, i) => `${scaleX(i)},${scaleY(v)}`).join(' ');
    const vPts = vLosses.map((v, i) => `${scaleX(i)},${scaleY(v)}`).join(' ');

    return {
      trainPoints: trPts,
      valPoints: vPts,
      maxLoss: max,
      minLoss: min,
      chartWidth: w,
      chartHeight: h,
    };
  }, [history]);

  if (!history || !history.epoch || history.epoch.length === 0) {
    return null;
  }

  const epochs = history.epoch;
  const padX = 45;
  const padY = 25;
  const range = maxLoss - minLoss || 1;
  const scaleX = (idx: number) => {
    if (epochs.length <= 1) return padX + (chartWidth - padX * 2) / 2;
    return padX + (idx / (epochs.length - 1)) * (chartWidth - padX * 2);
  };
  const scaleY = (val: number) => chartHeight - padY - ((val - minLoss) / range) * (chartHeight - padY * 2);

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-4 text-xs">
          <div className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-blue-500 inline-block" />
            <span className="font-medium text-foreground">Train Loss</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-pink-500 inline-block" />
            <span className="font-medium text-foreground">Val Loss</span>
          </div>
        </div>
        <div className="text-[11px] text-muted-foreground">
          {hoveredIdx !== null ? (
            <span className="font-mono">
              Epoch {epochs[hoveredIdx]}: Train Loss={history.train_loss[hoveredIdx]?.toFixed(3)}, Val Loss={history.val_loss[hoveredIdx]?.toFixed(3)}
            </span>
          ) : (
            'Hover on curve nodes to inspect per-epoch losses'
          )}
        </div>
      </div>

      <div className="rounded-lg border border-border bg-card/60 p-2 overflow-hidden">
        <svg
          viewBox={`0 0 ${chartWidth} ${chartHeight}`}
          className="w-full h-44 select-none"
        >
          {/* Grid lines */}
          <line x1={padX} y1={padY} x2={chartWidth - padX} y2={padY} stroke="currentColor" strokeOpacity="0.1" strokeDasharray="3 3" />
          <line x1={padX} y1={chartHeight / 2} x2={chartWidth - padX} y2={chartHeight / 2} stroke="currentColor" strokeOpacity="0.1" strokeDasharray="3 3" />
          <line x1={padX} y1={chartHeight - padY} x2={chartWidth - padX} y2={chartHeight - padY} stroke="currentColor" strokeOpacity="0.2" />

          {/* Y-axis labels */}
          <text x={padX - 8} y={padY + 4} textAnchor="end" className="text-[9px] fill-muted-foreground font-mono">{maxLoss.toFixed(1)}</text>
          <text x={padX - 8} y={chartHeight / 2 + 3} textAnchor="end" className="text-[9px] fill-muted-foreground font-mono">{((maxLoss + minLoss) / 2).toFixed(1)}</text>
          <text x={padX - 8} y={chartHeight - padY + 3} textAnchor="end" className="text-[9px] fill-muted-foreground font-mono">{minLoss.toFixed(1)}</text>

          {/* Lines */}
          <polyline
            fill="none"
            stroke="#3b82f6"
            strokeWidth="2.5"
            strokeLinecap="round"
            strokeLinejoin="round"
            points={trainPoints}
          />
          <polyline
            fill="none"
            stroke="#ec4899"
            strokeWidth="2.5"
            strokeLinecap="round"
            strokeLinejoin="round"
            points={valPoints}
          />

          {/* Interactive Points */}
          {epochs.map((ep, i) => {
            const cx = scaleX(i);
            const cyTrain = scaleY(history.train_loss[i]);
            const cyVal = scaleY(history.val_loss[i]);
            const isHovered = hoveredIdx === i;

            return (
              <g key={i} onMouseEnter={() => setHoveredIdx(i)} onMouseLeave={() => setHoveredIdx(null)} className="cursor-pointer">
                {/* X-axis label */}
                <text x={cx} y={chartHeight - 6} textAnchor="middle" className="text-[10px] fill-muted-foreground font-medium">
                  Ep {ep}
                </text>

                {/* Train node */}
                <circle
                  cx={cx}
                  cy={cyTrain}
                  r={isHovered ? 5 : 3.5}
                  fill="#3b82f6"
                  stroke="#ffffff"
                  strokeWidth="1.5"
                />

                {/* Val node */}
                <circle
                  cx={cx}
                  cy={cyVal}
                  r={isHovered ? 5 : 3.5}
                  fill="#ec4899"
                  stroke="#ffffff"
                  strokeWidth="1.5"
                />
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
}

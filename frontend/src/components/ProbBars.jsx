import { LABELS, LABEL_ORDER } from '../api.js'

export function ProbBars({ probabilities, compact = false }) {
  return (
    <div className={`probs ${compact ? 'compact' : ''}`}>
      {LABEL_ORDER.map((k) => {
        const v = probabilities?.[k] ?? 0
        return (
          <div className="prob-row" key={k}>
            <span className="prob-label">
              {LABELS[k].emoji} {!compact && LABELS[k].vi}
            </span>
            <div className="prob-track">
              <div className="prob-fill" style={{ width: `${v * 100}%`, background: LABELS[k].color }} />
            </div>
            <span className="prob-val">{(v * 100).toFixed(1)}%</span>
          </div>
        )
      })}
    </div>
  )
}

export function LabelBadge({ k, conf }) {
  if (!k) return <span className="badge err-badge">Lỗi</span>
  return (
    <span className={`badge ${k}`}>
      {LABELS[k].emoji} {LABELS[k].vi}
      {conf != null && <small> · {(conf * 100).toFixed(0)}%</small>}
    </span>
  )
}

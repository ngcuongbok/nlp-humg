import { useMemo, useRef, useState } from 'react'
import { predictMany, LABELS, LABEL_ORDER } from '../api.js'
import { LabelBadge, ProbBars } from './ProbBars.jsx'

const CHUNK = 64

// Đọc CSV đơn giản có hỗ trợ dấu ngoặc kép.
function parseCSV(text) {
  const rows = []
  let row = [], cell = '', q = false
  for (let i = 0; i < text.length; i++) {
    const c = text[i]
    if (q) {
      if (c === '"' && text[i + 1] === '"') { cell += '"'; i++ }
      else if (c === '"') q = false
      else cell += c
    } else if (c === '"') q = true
    else if (c === ',') { row.push(cell); cell = '' }
    else if (c === '\n' || c === '\r') {
      if (c === '\r' && text[i + 1] === '\n') i++
      row.push(cell); rows.push(row); row = []; cell = ''
    } else cell += c
  }
  if (cell || row.length) { row.push(cell); rows.push(row) }
  return rows.filter((r) => r.some((x) => x.trim()))
}

const csvEscape = (v) => {
  let s = String(v ?? '')
  if (/^[=+\-@]/.test(s)) s = "'" + s
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s
}

export default function BatchPanel({ ready }) {
  const [text, setText] = useState('')
  const [results, setResults] = useState([])
  const [progress, setProgress] = useState(null)
  const [error, setError] = useState('')
  const [filter, setFilter] = useState('all')
  const [csvInfo, setCsvInfo] = useState(null)
  const [expanded, setExpanded] = useState(null)
  const fileRef = useRef()

  const lines = useMemo(() => text.split(/\r?\n/).map((s) => s.trim()).filter(Boolean), [text])

  const onFile = async (e) => {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (!file) return
    const content = (await file.text()).replace(/^\ufeff/, '')
    if (file.name.toLowerCase().endsWith('.csv')) {
      const rows = parseCSV(content)
      if (!rows.length) return setError('Tệp CSV rỗng.')
      const header = rows[0].map((h) => h.trim())
      const guess = ['sentence', 'sentence_raw', 'text', 'comment', 'nhan_xet', 'cau']
        .map((n) => header.findIndex((h) => h.toLowerCase() === n))
        .find((i) => i >= 0)
      setCsvInfo({ name: file.name, header, rows: rows.slice(1), col: guess ?? 0 })
      setText(rows.slice(1).map((r) => (r[guess ?? 0] || '').replace(/\s+/g, ' ')).join('\n'))
    } else {
      setCsvInfo(null)
      setText(content)
    }
    setError('')
  }

  const pickColumn = (col) => {
    setCsvInfo((c) => ({ ...c, col }))
    setText(csvInfo.rows.map((r) => (r[col] || '').replace(/\s+/g, ' ')).join('\n'))
  }

  const run = async () => {
    if (!lines.length) return
    setError('')
    setResults([])
    setExpanded(null)
    setProgress({ done: 0, total: lines.length })
    const all = []
    try {
      for (let i = 0; i < lines.length; i += CHUNK) {
        const part = lines.slice(i, i + CHUNK)
        const res = await predictMany(part)
        res.results.forEach((r, j) => all.push({ ...r, index: i + j }))
        setResults([...all])
        setProgress({ done: Math.min(i + CHUNK, lines.length), total: lines.length })
      }
    } catch (e) {
      setError(e.message)
    } finally {
      setProgress(null)
    }
  }

  const counts = useMemo(() => {
    const c = { negative: 0, neutral: 0, positive: 0, error: 0 }
    results.forEach((r) => (r.error ? c.error++ : c[r.sentiment_key]++))
    return c
  }, [results])
  const valid = results.length - counts.error

  const shown = results.filter((r) =>
    filter === 'all' ? true : filter === 'error' ? r.error : r.sentiment_key === filter,
  )

  const exportCSV = () => {
    const head = ['stt', 'cau_goc', 'cau_sach', 'cau_tach_tu', 'nhan', 'do_tin_cay', 'prob_negative', 'prob_neutral', 'prob_positive', 'loi']
    const body = results.map((r) => [
      r.index + 1, r.sentence_raw, r.sentence_clean, r.sentence_segmented, r.sentiment,
      r.confidence?.toFixed(4), r.probabilities?.negative?.toFixed(4),
      r.probabilities?.neutral?.toFixed(4), r.probabilities?.positive?.toFixed(4), r.error,
    ])
    const csv = '\ufeff' + [head, ...body].map((row) => row.map(csvEscape).join(',')).join('\r\n')
    const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }))
    const a = Object.assign(document.createElement('a'), { href: url, download: 'ket_qua_cam_xuc.csv' })
    a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="stack">
      <section className="card">
        <div className="row between">
          <h2>Nhiều nhận xét — mỗi dòng một câu</h2>
          <div className="row">
            <input ref={fileRef} type="file" accept=".txt,.csv" hidden onChange={onFile} />
            <button className="btn ghost" onClick={() => fileRef.current.click()}>📂 Tải tệp .txt / .csv</button>
          </div>
        </div>
        {csvInfo && (
          <div className="row csv-pick">
            <span className="hint">📄 {csvInfo.name} — cột văn bản:</span>
            <select value={csvInfo.col} onChange={(e) => pickColumn(Number(e.target.value))}>
              {csvInfo.header.map((h, i) => (
                <option key={i} value={i}>{h || `Cột ${i + 1}`}</option>
              ))}
            </select>
          </div>
        )}
        <textarea
          rows={8}
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder={'Thầy dạy hay.\nPhòng học quá nóng.\nMôn học có 3 tín chỉ.'}
        />
        <div className="row between">
          <span className="hint">{lines.length} câu</span>
          <div className="row">
            <button className="btn ghost" onClick={() => { setText(''); setResults([]); setCsvInfo(null) }} disabled={!text && !results.length}>
              Xóa
            </button>
            <button className="btn primary" onClick={run} disabled={!ready || !!progress || !lines.length}>
              {progress ? <span className="spinner" /> : '🚀'} {progress ? `Đang xử lý ${progress.done}/${progress.total}` : 'Phân tích tất cả'}
            </button>
          </div>
        </div>
        {progress && (
          <div className="progress"><div style={{ width: `${(progress.done / progress.total) * 100}%` }} /></div>
        )}
        {error && <div className="alert">{error}</div>}
      </section>

      {results.length > 0 && (
        <>
          <section className="summary">
            {LABEL_ORDER.map((k) => (
              <button key={k} className={`stat ${k} ${filter === k ? 'sel' : ''}`} onClick={() => setFilter(filter === k ? 'all' : k)}>
                <div className="stat-emoji">{LABELS[k].emoji}</div>
                <div className="stat-num">{counts[k]}</div>
                <div className="stat-label">{LABELS[k].vi} · {valid ? ((counts[k] / valid) * 100).toFixed(1) : 0}%</div>
              </button>
            ))}
            <div className="stat total">
              <div className="stat-num">{results.length}</div>
              <div className="stat-label">Tổng{counts.error ? ` · ${counts.error} lỗi` : ''}</div>
              <div className="stack-bar">
                {LABEL_ORDER.map((k) => (
                  <div key={k} style={{ flex: counts[k], background: LABELS[k].color }} />
                ))}
              </div>
            </div>
          </section>

          <section className="card">
            <div className="row between">
              <div className="filters">
                {['all', ...LABEL_ORDER, ...(counts.error ? ['error'] : [])].map((f) => (
                  <button key={f} className={`chip ${filter === f ? 'on' : ''}`} onClick={() => setFilter(f)}>
                    {f === 'all' ? 'Tất cả' : f === 'error' ? 'Lỗi' : LABELS[f].vi}
                  </button>
                ))}
              </div>
              <button className="btn ghost" onClick={exportCSV}>⬇️ Xuất CSV</button>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr><th>#</th><th>Nhận xét</th><th>Nhãn</th><th className="hide-sm">Xác suất</th></tr>
                </thead>
                <tbody>
                  {shown.map((r) => (
                    <tr key={r.index} onClick={() => setExpanded(expanded === r.index ? null : r.index)} className="clickable">
                      <td className="muted">{r.index + 1}</td>
                      <td>
                        {r.sentence_raw}
                        {r.error && <div className="err small">{r.error}</div>}
                        {expanded === r.index && !r.error && (
                          <div className="mono small muted">↳ {r.sentence_segmented}</div>
                        )}
                      </td>
                      <td><LabelBadge k={r.sentiment_key} conf={r.confidence} /></td>
                      <td className="hide-sm" style={{ minWidth: 180 }}>
                        {!r.error && <ProbBars probabilities={r.probabilities} compact />}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  )
}

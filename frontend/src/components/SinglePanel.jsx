import { useState } from 'react'
import { predictOne, LABELS } from '../api.js'
import { ProbBars } from './ProbBars.jsx'

const EXAMPLES = [
  'Thầy dạy rất nhiệt tình, giảng bài dễ hiểu.',
  'Phòng học nóng, máy chiếu thường xuyên bị hỏng.',
  'Môn học có nhiều bài tập.',
  'Cô vui tính colonsmile nhưng chấm điểm hơi khó.',
  'Giáo trình cần cập nhật thêm ví dụ thực tế.',
]

export default function SinglePanel({ ready, onResult }) {
  const [text, setText] = useState('')
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [showDetail, setShowDetail] = useState(false)

  const analyze = async () => {
    if (!text.trim() || busy) return
    setBusy(true)
    setError('')
    try {
      const r = await predictOne(text)
      setResult(r)
      onResult?.(r)
    } catch (e) {
      setError(e.message)
      setResult(null)
    } finally {
      setBusy(false)
    }
  }

  const onKey = (e) => {
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) analyze()
  }

  const L = result ? LABELS[result.sentiment_key] : null

  return (
    <div className="grid-2">
      <section className="card">
        <h2>Nhập nhận xét</h2>
        <textarea
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={onKey}
          placeholder="Ví dụ: Giảng viên dạy rất hay và nhiệt tình..."
          rows={7}
          maxLength={5000}
        />
        <div className="row between">
          <span className="hint">{text.length}/5000 · Ctrl + Enter để phân tích</span>
          <div className="row">
            <button className="btn ghost" onClick={() => { setText(''); setResult(null); setError('') }} disabled={!text}>
              Xóa
            </button>
            <button className="btn primary" onClick={analyze} disabled={!ready || busy || !text.trim()}>
              {busy ? <span className="spinner" /> : '🔍'} {busy ? 'Đang phân tích...' : 'Phân tích'}
            </button>
          </div>
        </div>
        {!ready && <p className="hint warn">Đang chờ mô hình sẵn sàng...</p>}
        <div className="examples">
          <span className="hint">Thử câu mẫu:</span>
          {EXAMPLES.map((ex) => (
            <button key={ex} className="chip" onClick={() => setText(ex)}>
              {ex}
            </button>
          ))}
        </div>
      </section>

      <section className="card result-card">
        <h2>Kết quả</h2>
        {error && <div className="alert">{error}</div>}
        {!result && !error && (
          <div className="empty">
            <div className="empty-icon">🧠</div>
            <p>Nhập một nhận xét và bấm <b>Phân tích</b> để xem cảm xúc dự đoán.</p>
          </div>
        )}
        {result && (
          <>
            <div className={`verdict ${result.sentiment_key}`}>
              <div className="verdict-emoji">{L.emoji}</div>
              <div>
                <div className="verdict-label">{L.vi}</div>
                <div className="verdict-conf">Độ tin cậy {(result.confidence * 100).toFixed(1)}%</div>
              </div>
            </div>
            <ProbBars probabilities={result.probabilities} />

            {(result.was_truncated || result.review_punctuation) && (
              <div className="alert soft">
                {result.was_truncated && <div>⚠️ Câu dài {result.tokens_before_truncation} token, đã bị cắt.</div>}
                {result.review_punctuation && <div>⚠️ Câu chứa mã "dot"/"fraction" chưa xác minh.</div>}
              </div>
            )}

            <button className="link" onClick={() => setShowDetail((s) => !s)}>
              {showDetail ? '▾ Ẩn' : '▸ Xem'} các bước tiền xử lý
            </button>
            {showDetail && (
              <dl className="steps">
                <dt>Câu gốc</dt>
                <dd>{result.sentence_raw}</dd>
                <dt>Sau làm sạch</dt>
                <dd>{result.sentence_clean}</dd>
                <dt>Sau tách từ (VnCoreNLP)</dt>
                <dd className="mono">{result.sentence_segmented}</dd>
                <dt>Số token PhoBERT</dt>
                <dd>{result.tokens_before_truncation}</dd>
                {result.emoji_tokens?.length > 0 && (
                  <>
                    <dt>Mã emoji</dt>
                    <dd>{result.emoji_tokens.join(', ')}</dd>
                  </>
                )}
              </dl>
            )}
          </>
        )}
      </section>
    </div>
  )
}

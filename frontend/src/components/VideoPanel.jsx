import { useEffect, useMemo, useRef, useState } from 'react'
import { analyzeCues, extractSubtitles, LABELS, LABEL_ORDER } from '../api.js'
import { LabelBadge, ProbBars } from './ProbBars.jsx'

function tsToSeconds(ts) {
  if (!ts) return null
  const m = ts.replace(',', '.').match(/(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)/)
  if (!m) return null
  return Number(m[1] || 0) * 3600 + Number(m[2]) * 60 + Number(m[3])
}

function downloadText(content, filename, type) {
  const url = URL.createObjectURL(new Blob([content], { type }))
  const a = Object.assign(document.createElement('a'), { href: url, download: filename })
  a.click()
  URL.revokeObjectURL(url)
}

export default function VideoPanel({ ready }) {
  const [file, setFile] = useState(null)
  const [mediaUrl, setMediaUrl] = useState('')
  const [method, setMethod] = useState('auto')
  const [size, setSize] = useState('base')
  const [extracting, setExtracting] = useState(false)
  const [analyzing, setAnalyzing] = useState(false)
  const [extractMsg, setExtractMsg] = useState('')
  const [error, setError] = useState('')

  const [transcript, setTranscript] = useState('')
  const [format, setFormat] = useState('srt')
  const [analysis, setAnalysis] = useState(null)
  const [filter, setFilter] = useState('all')

  const fileRef = useRef()
  const playerRef = useRef()

  useEffect(() => {
    return () => {
      if (mediaUrl) URL.revokeObjectURL(mediaUrl)
    }
  }, [mediaUrl])

  const isVideo = file && /\.(mp4|mov|mkv|webm|avi|m4v)$/i.test(file.name)
  const isAudio = file && /\.(mp3|m4a|wav|flac|ogg)$/i.test(file.name)

  const onPickFile = (e) => {
    const f = e.target.files?.[0]
    e.target.value = ''
    if (!f) return
    if (mediaUrl) URL.revokeObjectURL(mediaUrl)
    setFile(f)
    setMediaUrl(/\.(mp4|mov|mkv|webm|avi|m4v|mp3|m4a|wav|flac|ogg)$/i.test(f.name) ? URL.createObjectURL(f) : '')
    setError('')
    setExtractMsg('')
  }

  const runExtract = async () => {
    if (!file || extracting) return
    setExtracting(true)
    setError('')
    setExtractMsg('')
    try {
      const res = await extractSubtitles(file, method, size)
      setTranscript(res.text)
      setFormat(res.format)
      setExtractMsg(res.message)
      setAnalysis(null)
    } catch (e) {
      setError(e.message)
    } finally {
      setExtracting(false)
    }
  }

  const runAnalyze = async () => {
    if (!transcript.trim() || analyzing) return
    setAnalyzing(true)
    setError('')
    try {
      const res = await analyzeCues(transcript, format)
      setAnalysis(res)
      setFilter('all')
    } catch (e) {
      setError(e.message)
    } finally {
      setAnalyzing(false)
    }
  }

  const seekTo = (startTs) => {
    const sec = tsToSeconds(startTs)
    if (sec != null && playerRef.current) {
      playerRef.current.currentTime = sec
      playerRef.current.play?.().catch(() => {})
    }
  }

  const results = analysis?.results || []
  const counts = analysis?.counts || { negative: 0, neutral: 0, positive: 0 }
  const errCount = analysis?.errors || 0
  const valid = results.length - errCount

  const shown = useMemo(
    () =>
      results.filter((r) =>
        filter === 'all' ? true : filter === 'error' ? r.error : r.sentiment_key === filter,
      ),
    [results, filter],
  )

  return (
    <div className="stack">
      <div className="grid-2">
        <section className="card">
          <h2>1. Chọn video, âm thanh hoặc phụ đề</h2>
          <input
            ref={fileRef}
            type="file"
            accept=".mp4,.mov,.mkv,.webm,.avi,.m4v,.mp3,.m4a,.wav,.flac,.ogg,.srt,.vtt,.txt"
            hidden
            onChange={onPickFile}
          />
          <div className="upload-box" onClick={() => fileRef.current.click()}>
            <div className="upload-icon">{file ? '🎞️' : '📁'}</div>
            <div>
              <strong>{file ? file.name : 'Nhấn để chọn tệp video / audio / .srt / .vtt / .txt'}</strong>
              <div className="hint">
                {file
                  ? `${(file.size / (1024 * 1024)).toFixed(2)} MB`
                  : 'Hỗ trợ MP4, MKV, MOV, WEBM, MP3, WAV, SRT, VTT, TXT'}
              </div>
            </div>
          </div>

          {mediaUrl && isVideo && (
            <video ref={playerRef} className="media-player" src={mediaUrl} controls />
          )}
          {mediaUrl && isAudio && (
            <audio ref={playerRef} className="media-player audio" src={mediaUrl} controls />
          )}

          <div className="row media-opts">
            <label className="field">
              <span className="hint">Chế độ trích xuất</span>
              <select value={method} onChange={(e) => setMethod(e.target.value)}>
                <option value="auto">Tự động (ưu tiên phụ đề nhúng)</option>
                <option value="asr">Nhận dạng giọng nói (Whisper)</option>
              </select>
            </label>
            <label className="field">
              <span className="hint">Mô hình Whisper</span>
              <select value={size} onChange={(e) => setSize(e.target.value)}>
                <option value="base">base (nhanh)</option>
                <option value="small">small (chính xác hơn)</option>
              </select>
            </label>
          </div>

          <div className="row between">
            <span className="hint">Có thể lấy phụ đề trước khi nạp mô hình cảm xúc.</span>
            <button className="btn primary" onClick={runExtract} disabled={!file || extracting}>
              {extracting ? <span className="spinner" /> : '🎙️'}{' '}
              {extracting ? 'Đang trích xuất...' : 'Lấy lời thoại / phụ đề'}
            </button>
          </div>
          {extractMsg && <div className="alert ok">{extractMsg}</div>}
        </section>

        <section className="card">
          <div className="row between" style={{ marginTop: 0 }}>
            <h2>2. Lời thoại & phân tích cảm xúc</h2>
            <div className="row">
              <select value={format} onChange={(e) => setFormat(e.target.value)}>
                <option value="srt">Định dạng SRT/VTT (có mốc giờ)</option>
                <option value="txt">Định dạng TXT (mỗi dòng 1 câu)</option>
              </select>
            </div>
          </div>

          <textarea
            rows={11}
            value={transcript}
            onChange={(e) => setTranscript(e.target.value)}
            placeholder={'Sau khi lấy phụ đề từ video/audio, nội dung sẽ hiện ở đây để bạn kiểm tra hoặc sửa trước khi phân tích.\n\nBạn cũng có thể dán trực tiếp nội dung SRT hoặc văn bản nhiều dòng.'}
          />

          <div className="row between">
            <button
              className="btn ghost"
              disabled={!transcript.trim()}
              onClick={() =>
                downloadText(
                  transcript,
                  format === 'srt' ? 'phu_de.srt' : 'loi_thoai.txt',
                  'text/plain;charset=utf-8',
                )
              }
            >
              ⬇️ Tải lời thoại
            </button>
            <button
              className="btn primary"
              onClick={runAnalyze}
              disabled={!ready || analyzing || !transcript.trim()}
            >
              {analyzing ? <span className="spinner" /> : '🔍'}{' '}
              {analyzing ? 'Đang phân tích...' : 'Phân tích cảm xúc'}
            </button>
          </div>
          {!ready && <p className="hint warn">Đang chờ mô hình cảm xúc sẵn sàng...</p>}
          {error && <div className="alert">{error}</div>}
        </section>
      </div>

      {analysis && (
        <>
          <section className="summary">
            {LABEL_ORDER.map((k) => (
              <button
                key={k}
                className={`stat ${k} ${filter === k ? 'sel' : ''}`}
                onClick={() => setFilter(filter === k ? 'all' : k)}
              >
                <div className="stat-emoji">{LABELS[k].emoji}</div>
                <div className="stat-num">{counts[k]}</div>
                <div className="stat-label">
                  {LABELS[k].vi} · {valid ? ((counts[k] / valid) * 100).toFixed(1) : 0}%
                </div>
              </button>
            ))}
            <div className="stat total">
              <div className="stat-num">{results.length}</div>
              <div className="stat-label">Tổng đoạn{errCount ? ` · ${errCount} lỗi` : ''}</div>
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
                {['all', ...LABEL_ORDER, ...(errCount ? ['error'] : [])].map((f) => (
                  <button
                    key={f}
                    className={`chip ${filter === f ? 'on' : ''}`}
                    onClick={() => setFilter(f)}
                  >
                    {f === 'all' ? 'Tất cả' : f === 'error' ? 'Lỗi' : LABELS[f].vi}
                  </button>
                ))}
              </div>
              <button
                className="btn ghost"
                onClick={() => downloadText(analysis.csv, 'ket_qua_video_cam_xuc.csv', 'text/csv;charset=utf-8')}
              >
                ⬇️ Xuất CSV
              </button>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>#</th>
                    {results.some((r) => r.start) && <th>Thời gian</th>}
                    <th>Lời thoại</th>
                    <th>Nhãn</th>
                    <th className="hide-sm">Xác suất</th>
                  </tr>
                </thead>
                <tbody>
                  {shown.map((r) => (
                    <tr
                      key={r.index}
                      className={r.start && mediaUrl ? 'clickable' : ''}
                      onClick={() => r.start && mediaUrl && seekTo(r.start)}
                      title={r.start && mediaUrl ? 'Nhấn để tua video tới đoạn này' : undefined}
                    >
                      <td className="muted">{r.index}</td>
                      {results.some((x) => x.start) && (
                        <td className="mono nowrap muted">
                          {r.start ? `${r.start} → ${r.end}` : '-'}
                        </td>
                      )}
                      <td>
                        {r.sentence_raw}
                        {r.error && <div className="err small">{r.error}</div>}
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

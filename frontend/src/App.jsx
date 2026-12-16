import { useCallback, useEffect, useState } from 'react'
import { getStatus, reloadModel } from './api.js'
import StatusBar from './components/StatusBar.jsx'
import SinglePanel from './components/SinglePanel.jsx'
import VideoPanel from './components/VideoPanel.jsx'
import BatchPanel from './components/BatchPanel.jsx'
import HistoryPanel from './components/HistoryPanel.jsx'

const TABS = [
  { id: 'single', label: 'Văn bản', icon: '✍️' },
  { id: 'video', label: 'Video / Phụ đề', icon: '🎬' },
  { id: 'batch', label: 'Hàng loạt', icon: '📋' },
  { id: 'history', label: 'Lịch sử', icon: '🕘' },
]

const HISTORY_KEY = 'sentiment_history_v1'

export default function App() {
  const [tab, setTab] = useState('single')
  const [status, setStatus] = useState(null)
  const [connError, setConnError] = useState('')
  const [history, setHistory] = useState(() => {
    try {
      return JSON.parse(localStorage.getItem(HISTORY_KEY)) || []
    } catch {
      return []
    }
  })

  const refresh = useCallback(async () => {
    try {
      const s = await getStatus()
      setStatus(s)
      setConnError('')
      return s
    } catch (e) {
      setConnError(e.message)
      return null
    }
  }, [])

  useEffect(() => {
    let timer
    const loop = async () => {
      const s = await refresh()
      timer = setTimeout(loop, s?.ready ? 15000 : 1500)
    }
    loop()
    return () => clearTimeout(timer)
  }, [refresh])

  useEffect(() => {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(history.slice(0, 200)))
  }, [history])

  const addHistory = (item) =>
    setHistory((h) => [{ ...item, time: new Date().toISOString() }, ...h].slice(0, 200))

  const onReload = async () => {
    try {
      setStatus(await reloadModel())
    } catch (e) {
      setConnError(e.message)
    }
  }

  const ready = !!status?.ready

  return (
    <div className="app">
      <header className="hero">
        <div>
          <h1>💬 Phân tích cảm xúc phản hồi sinh viên</h1>
          <p className="subtitle">
            PhoBERT fine-tune trên UIT-VSFC · làm sạch → tách từ VnCoreNLP → phân loại Tiêu cực / Trung
            tính / Tích cực
          </p>
        </div>
        <StatusBar status={status} connError={connError} onReload={onReload} onStatus={setStatus} />
      </header>

      <nav className="tabs">
        {TABS.map((t) => (
          <button
            key={t.id}
            className={`tab ${tab === t.id ? 'active' : ''}`}
            onClick={() => setTab(t.id)}
          >
            <span>{t.icon}</span> {t.label}
            {t.id === 'history' && history.length > 0 && <span className="count">{history.length}</span>}
          </button>
        ))}
      </nav>

      <main>
        {tab === 'single' && <SinglePanel ready={ready} onResult={addHistory} />}
        {tab === 'video' && <VideoPanel ready={ready} />}
        {tab === 'batch' && <BatchPanel ready={ready} />}
        {tab === 'history' && <HistoryPanel history={history} onClear={() => setHistory([])} />}
      </main>

      <footer>
        Xác suất softmax chưa hiệu chỉnh (calibration). Mô hình có thể sai với câu mỉa mai, cảm xúc trái chiều
        hoặc văn bản ngoài miền phản hồi sinh viên.
      </footer>
    </div>
  )
}

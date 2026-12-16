import { useState } from 'react'
import { hfLogin } from '../api.js'

export default function StatusBar({ status, connError, onReload, onStatus }) {
  const [open, setOpen] = useState(false)
  const [token, setToken] = useState('')
  const [tokenErr, setTokenErr] = useState('')
  const needHf = status?.state === 'error' && /Hugging Face|tokenizer PhoBERT/i.test(status?.message || '')

  const submitToken = async (e) => {
    e.preventDefault()
    setTokenErr('')
    try {
      onStatus?.(await hfLogin(token))
      setToken('')
    } catch (err) {
      setTokenErr(err.message)
    }
  }
  let cls = 'loading'
  let text = 'Đang kết nối backend...'
  if (connError) {
    cls = 'error'
    text = 'Mất kết nối backend'
  } else if (status?.state === 'ready') {
    cls = 'ready'
    text = 'Mô hình sẵn sàng'
  } else if (status?.state === 'error') {
    cls = 'error'
    text = 'Lỗi nạp mô hình'
  } else if (status) {
    cls = 'loading'
    text = 'Đang nạp mô hình...'
  }
  const info = status?.info || {}

  return (
    <div className="status-wrap">
      <button className={`status ${cls}`} onClick={() => setOpen((o) => !o)} title="Xem chi tiết">
        <span className="dot" />
        {text}
        <span className="caret">{open ? '▴' : '▾'}</span>
      </button>
      {(open || cls === 'error') && (
        <div className="status-panel">
          {connError && <p className="err">{connError}</p>}
          {status?.message && cls !== 'ready' && <p className={cls === 'error' ? 'err' : ''}>{status.message}</p>}
          {status?.state === 'ready' && (
            <dl className="info">
              <dt>Runtime</dt><dd>{info.runtime || 'PyTorch'}</dd>
              <dt>Pooling</dt><dd>{info.pooling?.toUpperCase()}</dd>
              <dt>Best epoch</dt><dd>{info.best_epoch}</dd>
              <dt>Val Macro-F1</dt><dd>{info.best_val_macro_f1 != null ? (info.best_val_macro_f1 * 100).toFixed(2) + '%' : '-'}</dd>
              <dt>Learning rate</dt><dd>{info.learning_rate}</dd>
              <dt>Dropout</dt><dd>{info.dropout}</dd>
              <dt>Max length</dt><dd>{info.max_length}</dd>
              <dt>Thiết bị</dt><dd>{info.device}</dd>
            </dl>
          )}
          {status?.logs?.length > 0 && cls !== 'ready' && (
            <pre className="logs">{status.logs.slice(-8).join('\n')}</pre>
          )}
          {needHf && (
            <form className="hf-form" onSubmit={submitToken}>
              <p>
                Mô hình cần tokenizer của <b>vinai/phobert-base</b> (repo yêu cầu đăng nhập). Mở{' '}
                <a href="https://huggingface.co/vinai/phobert-base" target="_blank" rel="noreferrer">trang model</a>{' '}
                bấm đồng ý điều khoản, tạo token tại{' '}
                <a href="https://huggingface.co/settings/tokens" target="_blank" rel="noreferrer">Settings → Tokens</a>{' '}
                (quyền Read) rồi dán vào đây. Chỉ cần làm một lần.
              </p>
              <div className="row">
                <input type="password" placeholder="hf_..." value={token} onChange={(e) => setToken(e.target.value)} />
                <button className="btn small" disabled={!token.trim()}>Lưu & nạp</button>
              </div>
              {tokenErr && <p className="err">{tokenErr}</p>}
            </form>
          )}
          {status?.state === 'error' && (
            <button className="btn small" onClick={onReload}>↻ Thử nạp lại</button>
          )}
        </div>
      )}
    </div>
  )
}

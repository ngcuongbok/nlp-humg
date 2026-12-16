async function request(path, options = {}) {
  let res
  try {
    res = await fetch(path, {
      headers: { 'Content-Type': 'application/json' },
      ...options,
    })
  } catch {
    throw new Error('Không kết nối được backend Flask. Hãy kiểm tra cửa sổ backend đang chạy.')
  }
  let data = null
  try {
    data = await res.json()
  } catch {
    if (!res.ok) throw new Error(`Backend trả lỗi ${res.status}. Có thể backend chưa khởi động xong.`)
  }
  if (!res.ok) throw new Error(data?.error || `Lỗi ${res.status}`)
  return data
}

export const getStatus = () => request('/api/status')
export const reloadModel = () => request('/api/reload', { method: 'POST' })
export const hfLogin = (token) =>
  request('/api/hf-login', { method: 'POST', body: JSON.stringify({ token }) })
export const predictOne = (text) =>
  request('/api/predict', { method: 'POST', body: JSON.stringify({ text }) })
export const predictMany = (texts) =>
  request('/api/predict', { method: 'POST', body: JSON.stringify({ texts }) })

export async function extractSubtitles(file, method = 'auto', size = 'base') {
  const form = new FormData()
  form.append('file', file)
  form.append('method', method)
  form.append('size', size)
  let res
  try {
    res = await fetch('/api/subtitles', { method: 'POST', body: form })
  } catch {
    throw new Error('Không kết nối được backend Flask. Hãy kiểm tra cửa sổ backend đang chạy.')
  }
  let data = null
  try {
    data = await res.json()
  } catch {
    if (!res.ok) throw new Error(`Backend trả lỗi ${res.status}.`)
  }
  if (!res.ok) throw new Error(data?.error || `Lỗi ${res.status}`)
  return data
}

export const analyzeCues = (text, format = 'srt') =>
  request('/api/analyze', { method: 'POST', body: JSON.stringify({ text, format }) })

export const LABELS = {
  negative: { vi: 'Tiêu cực', emoji: '😞', color: 'var(--neg)' },
  neutral: { vi: 'Trung tính', emoji: '😐', color: 'var(--neu)' },
  positive: { vi: 'Tích cực', emoji: '😊', color: 'var(--pos)' },
}
export const LABEL_ORDER = ['negative', 'neutral', 'positive']

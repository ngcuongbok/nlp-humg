import { LabelBadge } from './ProbBars.jsx'

export default function HistoryPanel({ history, onClear }) {
  if (!history.length)
    return (
      <section className="card empty">
        <div className="empty-icon">🕘</div>
        <p>Chưa có lịch sử. Các câu phân tích ở tab <b>Một nhận xét</b> sẽ được lưu tại đây (trên trình duyệt này).</p>
      </section>
    )
  return (
    <section className="card">
      <div className="row between">
        <h2>Lịch sử phân tích ({history.length})</h2>
        <button className="btn ghost" onClick={() => confirm('Xóa toàn bộ lịch sử?') && onClear()}>🗑️ Xóa lịch sử</button>
      </div>
      <div className="table-wrap">
        <table>
          <thead>
            <tr><th>Thời gian</th><th>Nhận xét</th><th>Nhãn</th></tr>
          </thead>
          <tbody>
            {history.map((h, i) => (
              <tr key={i}>
                <td className="muted nowrap">{new Date(h.time).toLocaleString('vi-VN')}</td>
                <td>{h.sentence_raw}</td>
                <td><LabelBadge k={h.sentiment_key} conf={h.confidence} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}
